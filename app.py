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
    """가격 문자열을 숫자로 변환"""
    try:
        if not price_str or str(price_str).strip() in ['-', '']:
            return 0
        return int(str(price_str).replace(',', ''))
    except:
        return 0


def extract_kg_unit(unit_str):
    """단위 문자열에서 kg 수치 추출"""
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
    """API 호출 함수"""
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
    """
    데이터 수집 및 전처리 (오류 수정됨)
    """
    wholesale_df = fetch_kamis_data("02", target_date)
    retail_df = fetch_kamis_data("01", target_date)

    if wholesale_df.empty or retail_df.empty:
        return pd.DataFrame()

    try:
        wholesale_df.columns = [c.lower() for c in wholesale_df.columns]
        retail_df.columns = [c.lower() for c in retail_df.columns]

        # 상품(04) 등급 필터링
        w_filtered = wholesale_df[wholesale_df['rank_code'] == '04'].copy()
        r_filtered = retail_df[retail_df['rank_code'] == '04'].copy()

        # 컬럼 선택
        w_cols = ['item_name', 'kind_name', 'unit', 'dpr1', 'dpr3', 'dpr5', 'dpr6']
        r_cols = ['item_name', 'kind_name', 'dpr1']

        w_df = w_filtered[w_cols].copy()
        r_df = r_filtered[r_cols].rename(columns={'dpr1': 'retail_price'})

        # 데이터 병합
        merged = pd.merge(w_df, r_df, on=['item_name', 'kind_name'], how='inner')

        # === [수정된 부분] 소매가격을 먼저 숫자로 변환합니다! ===
        # (이 코드가 필터링보다 먼저 나와야 에러가 안 납니다)
        merged['retail_price'] = merged['retail_price'].apply(clean_price)

        # 과거 데이터 단위 보정 함수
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

        # 0원 데이터 제거 (이제 retail_price가 숫자이므로 에러 안 남)
        merged = merged[(merged['price_now'] > 0) & (merged['retail_price'] > 0)]

        # 최종 데이터 정리
        merged['품목'] = merged['item_name']
        merged['품종'] = merged['kind_name']
        merged['단위'] = merged['unit']
        merged['등급'] = '상품'

        merged['도매가격(매입)'] = merged['price_now']
        merged['1달전'] = merged['price_month']
        merged['1년전'] = merged['price_year']
        merged['소매가격(시중)'] = merged['retail_price']  # 이미 변환됨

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


def predict_trend_smart(row):
    """AI 예측 로직"""
    try:
        now = row['도매가격(매입)']
        week = row['price_week']
        month = row['1달전']

        if now == 0 or week == 0:
            return "분석 불가 ❓"

        short_trend = now - week
        mid_trend = now - month if month > 0 else 0

        if short_trend > 0 and mid_trend > 0:
            return "🔥 강력 상승 (서둘러 확보!)"
        elif short_trend > 0 and mid_trend < 0:
            return "📈 반등 시작 (바닥 찍고 상승 중)"
        elif short_trend < 0 and mid_trend > 0:
            return "📉 조정 중 (상승세 꺾임)"
        elif short_trend < 0 and mid_trend < 0:
            return "❄️ 하락세 (당분간 관망)"
        else:
            return "➖ 보합 (변동 적음)"
    except:
        return "분석 불가 ❓"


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
    st.header("📊 농축수산물 가격 비교 & AI 예측")
    st.write(f"**{search_date.strftime('%Y-%m-%d')}** 기준, 과거 데이터 단위 보정을 통해 정확한 시세 흐름을 분석합니다.")

    if st.button("데이터 분석 시작하기"):
        with st.spinner(f"{search_date} 데이터 수신 및 분석 중..."):
            df = get_market_data(search_date)

            if not df.empty:
                df_sorted = df.sort_values(by='마진율(%)', ascending=False)

                st.subheader("📌 품목별 마진 및 과거 시세 비교")
                display_cols = ['품목', '품종', '단위', '도매가격(매입)', '소매가격(시중)', '마진율(%)', '1달전', '1년전']
                st.dataframe(
                    df_sorted[display_cols].style.format("{:,} 원", subset=['도매가격(매입)', '소매가격(시중)', '1달전', '1년전'])
                    .format("{} %", subset=['마진율(%)'])
                    .background_gradient(cmap='Reds', subset=['마진율(%)']),
                    use_container_width=True
                )

                if len(df_sorted) > 0:
                    top_item = df_sorted.iloc[0]
                    item_name = top_item['품목']
                    kind_name = top_item['품종']

                    st.success(f"🎉 **이번 주 전략 품목: {item_name} ({kind_name})**")

                    col1, col2, col3 = st.columns(3)
                    col1.metric("그린푸드 매입가", f"{top_item['도매가격(매입)']:,}원")
                    col2.metric("시중 평균가", f"{top_item['소매가격(시중)']:,}원")
                    col3.metric("고객 혜택 (할인폭)", f"{top_item['가격차이(마진)']:,}원 Save!")

                    st.markdown("---")

                    st.subheader(f"🤖 '{item_name}' 가격 추세 분석 (AI)")
                    trend_result = predict_trend_smart(top_item)

                    col_a, col_b = st.columns([2, 1])
                    with col_a:
                        st.info(f"AI 분석 결과: **{trend_result}**")
                        st.caption("※ 단기(1주), 중기(1개월) 시세 흐름을 종합 판단")
                    with col_b:
                        chart_data = pd.DataFrame({
                            '시기': ['1년 전', '1달 전', '1주일 전', '오늘'],
                            '가격': [top_item['1년전'], top_item['1달전'], top_item['price_week'], top_item['도매가격(매입)']]
                        })
                        chart_data = chart_data[chart_data['가격'] > 0]
                        st.line_chart(chart_data.set_index('시기'))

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