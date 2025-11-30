import streamlit as st
import pandas as pd
import numpy as np
import os
import time
import requests
import re
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont
import platform
import matplotlib.pyplot as plt
from matplotlib import font_manager, rc
from datetime import datetime, timedelta

# [NEW] 머신러닝 라이브러리 추가
from sklearn.linear_model import LinearRegression

# 1. 환경 설정 로드
load_dotenv()

# 2. 페이지 기본 설정
st.set_page_config(
    page_title="현대백화점 x 그린푸드: 물가안정",
    page_icon="🛒",
    layout="wide"
)

# 3. 한글 폰트 설정
if platform.system() == 'Darwin':  # 맥
    rc('font', family='AppleGothic')
elif platform.system() == 'Windows':  # 윈도우
    font_path = "c:/Windows/Fonts/malgun.ttf"
    if os.path.exists(font_path):
        font_name = font_manager.FontProperties(fname=font_path).get_name()
        rc('font', family=font_name)
    else:
        pass
plt.rcParams['axes.unicode_minus'] = False


# === 기능 함수들 ===

def clean_price(price_str):
    try:
        if not price_str or str(price_str).strip() in ['-', '']:
            return 0
        return int(str(price_str).replace(',', ''))
    except:
        return 0


def extract_kg_unit(unit_str):
    try:
        unit_str = str(unit_str).lower().replace(' ', '').replace(',', '')
        if 'kg' in unit_str:
            number = re.findall(r"([\d\.]+)", unit_str)[0]
            return float(number)
        elif 'g' in unit_str and 'kg' not in unit_str:
            number = re.findall(r"([\d\.]+)", unit_str)[0]
            return float(number) / 1000.0
        else:
            return 1.0
    except:
        return 1.0


def fetch_kamis_data(cls_code, target_date):
    api_key = os.getenv("KAMIS_CERT_KEY")
    api_id = os.getenv("KAMIS_CERT_ID")
    reg_day = target_date.strftime("%Y-%m-%d")

    url = "http://www.kamis.or.kr/service/price/xml.do"
    params = {
        "action": "dailyPriceByCategoryList",
        "p_product_cls_code": cls_code,
        "p_regday": reg_day,
        "p_convert_kg_yn": "Y",
        "p_item_category_code": "200",
        "p_cert_key": api_key,
        "p_cert_id": api_id,
        "p_returntype": "json"
    }

    try:
        response = requests.get(url, params=params)
        if response.status_code == 200:
            data_json = response.json()
            if "data" in data_json:
                if isinstance(data_json["data"], dict) and "item" in data_json["data"]:
                    return pd.DataFrame(data_json["data"]["item"])
                elif isinstance(data_json["data"], list):
                    return pd.DataFrame(data_json["data"])
        return pd.DataFrame()
    except Exception as e:
        st.error(f"API 호출 중 오류: {e}")
        return pd.DataFrame()


def get_market_data(target_date):
    wholesale_df = fetch_kamis_data("02", target_date)
    retail_df = fetch_kamis_data("01", target_date)

    if wholesale_df.empty or retail_df.empty:
        return pd.DataFrame()

    try:
        wholesale_df.columns = [c.lower() for c in wholesale_df.columns]
        retail_df.columns = [c.lower() for c in retail_df.columns]

        w_filtered = wholesale_df[wholesale_df['rank_code'] == '04'].copy()
        r_filtered = retail_df[retail_df['rank_code'] == '04'].copy()

        w_cols = ['item_name', 'kind_name', 'unit', 'dpr1', 'dpr3', 'dpr5', 'dpr6']
        r_cols = ['item_name', 'kind_name', 'dpr1']

        w_df = w_filtered[w_cols].copy()
        r_df = r_filtered[r_cols].rename(columns={'dpr1': 'retail_price'})

        merged = pd.merge(w_df, r_df, on=['item_name', 'kind_name'], how='inner')
        merged['retail_price'] = merged['retail_price'].apply(clean_price)

        def normalize_prices(row):
            divider = extract_kg_unit(row['unit'])
            p_now = clean_price(row['dpr1'])
            p_week = clean_price(row['dpr3'])
            p_month = clean_price(row['dpr5'])
            p_year = clean_price(row['dpr6'])

            if divider > 1.0:
                p_month = int(p_month / divider)
                p_year = int(p_year / divider)

            return pd.Series([p_now, p_week, p_month, p_year])

        merged[['price_now', 'price_week', 'price_month', 'price_year']] = merged.apply(normalize_prices, axis=1)
        merged = merged[(merged['price_now'] > 0) & (merged['retail_price'] > 0)]

        merged['품목'] = merged['item_name']
        merged['품종'] = merged['kind_name']
        merged['단위'] = merged['unit']
        merged['등급'] = '상품'

        merged['도매가격(매입)'] = merged['price_now']
        merged['1달전'] = merged['price_month']
        merged['1년전'] = merged['price_year']
        merged['소매가격(시중)'] = merged['retail_price']

        merged['가격차이(마진)'] = merged['소매가격(시중)'] - merged['도매가격(매입)']
        merged['마진율(%)'] = merged.apply(
            lambda x: round((x['가격차이(마진)'] / x['도매가격(매입)']) * 100, 1) if x['도매가격(매입)'] > 0 else 0, axis=1
        )

        final_df = merged[
            ['품목', '품종', '단위', '등급', '도매가격(매입)', '소매가격(시중)', '가격차이(마진)', '마진율(%)', '1달전', '1년전', 'price_week']]

        if not final_df.empty:
            date_str = target_date.strftime('%Y-%m-%d')
            st.toast(f"📅 {date_str} 데이터 로드 성공!", icon="✅")

        return final_df

    except Exception as e:
        st.error(f"데이터 처리 중 오류: {e}")
        return pd.DataFrame()


# [핵심] 머신러닝 예측 함수 (Day 11 LinearRegression 활용)
def predict_future_price(row):
    """
    과거 데이터(1년전, 1달전, 1주전, 오늘)를 사용해 선형 회귀 모델을 학습시키고,
    7일 후(다음 주)의 가격을 예측합니다.
    """
    try:
        # 1. 학습 데이터 준비 (X: 시간, y: 가격)
        # 시간은 '오늘(0)'을 기준으로 상대적인 날짜로 변환
        # 1년전(-365), 1달전(-30), 1주전(-7), 오늘(0)
        X = np.array([[-365], [-30], [-7], [0]])
        y = np.array([row['1년전'], row['1달전'], row['price_week'], row['도매가격(매입)']])

        # 가격이 0인 데이터(결측치)는 제외하고 학습
        valid_idx = y > 0
        if np.sum(valid_idx) < 2:  # 유효한 데이터 점이 2개 미만이면 직선을 못 그음
            return "분석 불가 ❓", 0

        X_train = X[valid_idx].reshape(-1, 1)
        y_train = y[valid_idx]

        # 2. 모델 생성 및 학습 (Linear Regression)
        model = LinearRegression()
        model.fit(X_train, y_train)

        # 3. 미래 예측 (7일 후 = +7)
        future_day = np.array([[7]])
        predicted_price = model.predict(future_day)[0]

        # 4. 결과 해석
        current_price = row['도매가격(매입)']
        diff = predicted_price - current_price

        # 기울기(coefficient)를 보면 추세를 알 수 있음
        slope = model.coef_[0]

        if slope > 5:  # 기울기가 가파르게 상승
            msg = f"🔥 급등 예상 (+{int(diff):,}원)"
        elif slope > 0:
            msg = f"📈 완만 상승 (+{int(diff):,}원)"
        elif slope < -5:
            msg = f"❄️ 급락 예상 ({int(diff):,}원)"
        elif slope < 0:
            msg = f"📉 완만 하락 ({int(diff):,}원)"
        else:
            msg = "➖ 보합 유지"

        return msg, int(predicted_price)

    except Exception as e:
        return "분석 오류 ⚠️", 0


def generate_heendy_image(item_name):
    img = Image.new('RGB', (512, 512), color=(240, 248, 255))
    d = ImageDraw.Draw(img)
    text = f"Heendy x {item_name}\n\n(AI Image Generated)"
    try:
        font = ImageFont.truetype("malgun.ttf", 40)
        d.text((50, 200), text, font=font, fill=(0, 0, 139))
    except:
        d.text((150, 230), text, fill=(0, 0, 139))
    return img


# === 화면 구성 ===

with st.sidebar:
    st.title("🚀 물가안정 프로젝트")
    st.markdown("**현대그린푸드 X 현대백화점**")
    menu = st.radio("메뉴를 선택하세요", ["1. 가격 분석 대시보드", "2. AI 홍보물 생성"])
    st.markdown("---")
    st.subheader("📅 조회 날짜 설정")
    search_date = st.date_input("분석할 날짜를 선택하세요", value=datetime.now(), max_value=datetime.now())
    st.caption("※ 주말/공휴일은 데이터가 없을 수 있습니다.")
    st.markdown("---")
    if os.getenv("KAMIS_CERT_KEY"):
        st.success("🔑 API Key 로드 완료")
    else:
        st.error("❌ .env 파일 확인 필요")

if menu == "1. 가격 분석 대시보드":
    st.header("📊 농축수산물 가격 비교 & 머신러닝 예측")
    st.write(f"**{search_date.strftime('%Y-%m-%d')}** 기준, 과거 데이터를 기반으로 **선형 회귀(Linear Regression)** 모델이 미래 가격을 예측합니다.")

    if st.button("데이터 분석 시작하기"):
        with st.spinner(f"{search_date} 데이터 수신 및 머신러닝 분석 중..."):
            df = get_market_data(search_date)

            if not df.empty:
                # 1. 전체 데이터 표
                df_sorted = df.sort_values(by='마진율(%)', ascending=False)

                st.subheader("📌 품목별 마진 현황 (전체 리스트)")
                display_cols = ['품목', '품종', '단위', '도매가격(매입)', '소매가격(시중)', '마진율(%)', '1달전', '1년전']
                st.dataframe(
                    df_sorted[display_cols].style.format("{:,} 원", subset=['도매가격(매입)', '소매가격(시중)', '1달전', '1년전'])
                    .format("{} %", subset=['마진율(%)'])
                    .background_gradient(cmap='Reds', subset=['마진율(%)']),
                    use_container_width=True
                )

                st.markdown("---")

                # 2. Top 5 탭 구성
                st.subheader("🏆 이번 주 전략 품목 Top 5 (AI 정밀 분석)")
                top_5_items = df_sorted.head(5)
                tabs = st.tabs([f"🥇 {row['품목']}" if i == 0 else f"{i + 1}위 {row['품목']}" for i, row in
                                enumerate(top_5_items.to_dict('records'))])

                for i, tab in enumerate(tabs):
                    with tab:
                        row = top_5_items.iloc[i]
                        item_name = row['품목']
                        kind_name = row['품종']

                        st.markdown(f"### {i + 1}위: **{item_name}** ({kind_name})")

                        col1, col2, col3 = st.columns(3)
                        col1.metric("그린푸드 매입가", f"{row['도매가격(매입)']:,}원")
                        col2.metric("시중 평균가", f"{row['소매가격(시중)']:,}원")
                        col3.metric("예상 마진", f"{row['가격차이(마진)']:,}원 ({row['마진율(%)']}%)")

                        st.markdown("---")

                        # [AI 예측 실행]
                        msg, pred_price = predict_future_price(row)

                        col_a, col_b = st.columns([1, 2])
                        with col_a:
                            st.info(f"🤖 AI 예측 (7일 후): **{msg}**")
                            st.write(f"예상 가격: **약 {pred_price:,}원**")
                            st.caption("Linear Regression 모델 적용")

                        with col_b:
                            # 차트 데이터 (예측값 포함!)
                            chart_df = pd.DataFrame({
                                'Date Point': [-365, -30, -7, 0, 7],
                                'Label': ['1년 전', '1달 전', '1주일 전', '오늘', '7일 후(예측)'],
                                'Price': [row['1년전'], row['1달전'], row['price_week'], row['도매가격(매입)'], pred_price]
                            })
                            # 0원 제외
                            chart_df = chart_df[chart_df['Price'] > 0]

                            st.line_chart(
                                chart_df.set_index('Label')['Price']
                            )

            else:
                st.error("데이터를 불러올 수 없습니다.")
                st.warning("팁: 주말이나 공휴일에는 데이터가 없습니다. 평일 날짜로 변경해보세요!")

elif menu == "2. AI 홍보물 생성":
    st.header("🎨 흰디(Heendy) 홍보 포스터 제작")
    input_item = st.text_input("홍보할 품목 이름을 입력하세요 (예: 배추)", value="배추")

    if st.button("AI 포스터 생성하기"):
        with st.spinner(f"흰디가 '{input_item}' 그림을 그리는 중입니다..."):
            time.sleep(2)
            img = generate_heendy_image(input_item)
            st.image(img, caption=f"{input_item} x Heendy Collaboration", width=400)
            st.success("생성이 완료되었습니다! 마우스 우클릭으로 저장하세요.")