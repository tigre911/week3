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
import altair as alt

# 머신러닝 & 딥러닝 라이브러리
from sklearn.linear_model import LinearRegression
import torch
from diffusers import StableDiffusionPipeline

# 1. 환경 설정 로드
load_dotenv()

# 2. 페이지 기본 설정
st.set_page_config(
    page_title="현대백화점 x 그린푸드",
    page_icon="🛒",
    layout="wide"
)

# 3. 한글 폰트 & 차트 설정
if platform.system() == 'Darwin':
    rc('font', family='AppleGothic')
elif platform.system() == 'Windows':
    font_path = "c:/Windows/Fonts/malgun.ttf"
    if os.path.exists(font_path):
        font_name = font_manager.FontProperties(fname=font_path).get_name()
        rc('font', family=font_name)
plt.rcParams['axes.unicode_minus'] = False


# === [NEW] 딥러닝 모델 로드 함수 (캐싱 사용) ===
# === [수정된 함수] 딥러닝 모델 로드 (안전장치 추가) ===
@st.cache_resource
def load_diffusion_model():
    """
    Stable Diffusion 모델을 메모리에 로드합니다.
    """
    model_id = "runwayml/stable-diffusion-v1-5"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        if device == "cuda":
            pipe = StableDiffusionPipeline.from_pretrained(
                model_id, torch_dtype=torch.float16
            )
        else:
            pipe = StableDiffusionPipeline.from_pretrained(model_id)

        pipe = pipe.to(device)

        # === LoRA 로드 시도 ===
        # (파일 이름을 확인해서 정확히 적어주세요!)
        # 윈도우 절대 경로 사용 예시
        lora_path = "./models/pytorch_lora_weights.safetensors"

        if os.path.exists(lora_path):
            try:
                pipe.load_lora_weights(lora_path)
                print(f"✅ LoRA 로드 성공: {lora_path}")
            except Exception as e:
                print(f"⚠️ LoRA 로드 실패 (손상된 파일일 수 있음): {e}")
        else:
            print(f"ℹ️ LoRA 파일이 없습니다 ({lora_path}). 기본 모델을 사용합니다.")
            # 파일이 없어도 에러를 내지 않고 pipe를 반환합니다!

        return pipe

    except Exception as e:
        print(f"❌ 모델 로드 중 치명적 오류: {e}")
        return None


# === 기능 함수들 ===

def clean_price(price_str):
    try:
        if not price_str or str(price_str).strip() in ['-', '']: return 0
        return int(str(price_str).replace(',', ''))
    except:
        return 0


def extract_kg_unit(unit_str):
    try:
        unit_str = str(unit_str).lower().replace(' ', '').replace(',', '')
        if 'kg' in unit_str:
            return float(re.findall(r"([\d\.]+)", unit_str)[0])
        elif 'g' in unit_str and 'kg' not in unit_str:
            return float(re.findall(r"([\d\.]+)", unit_str)[0]) / 1000.0
        else:
            return 1.0
    except:
        return 1.0


def fetch_kamis_data(cls_code, target_date):
    api_key = os.getenv("KAMIS_CERT_KEY")
    api_id = os.getenv("KAMIS_CERT_ID")
    reg_day = target_date.strftime("%Y-%m-%d")
    url = "http://www.kamis.or.kr/service/price/xml.do"
    params = {"action": "dailyPriceByCategoryList", "p_product_cls_code": cls_code, "p_regday": reg_day,
              "p_convert_kg_yn": "Y", "p_item_category_code": "200", "p_cert_key": api_key, "p_cert_id": api_id,
              "p_returntype": "json"}
    try:
        response = requests.get(url, params=params)
        if response.status_code == 200:
            data = response.json()
            if "data" in data:
                if isinstance(data["data"], dict) and "item" in data["data"]:
                    return pd.DataFrame(data["data"]["item"])
                elif isinstance(data["data"], list):
                    return pd.DataFrame(data["data"])
        return pd.DataFrame()
    except:
        return pd.DataFrame()


def get_market_data(target_date):
    w_df = fetch_kamis_data("02", target_date)
    r_df = fetch_kamis_data("01", target_date)
    if w_df.empty or r_df.empty: return pd.DataFrame()

    try:
        w_df.columns = [c.lower() for c in w_df.columns]
        r_df.columns = [c.lower() for c in r_df.columns]
        w_filtered = w_df[w_df['rank_code'] == '04'].copy()
        r_filtered = r_df[r_df['rank_code'] == '04'].copy()

        w_cols = ['item_name', 'kind_name', 'unit', 'dpr1', 'dpr3', 'dpr4', 'dpr5', 'dpr6']
        r_cols = ['item_name', 'kind_name', 'dpr1']
        merged = pd.merge(w_filtered[w_cols], r_filtered[r_cols].rename(columns={'dpr1': 'retail_price'}),
                          on=['item_name', 'kind_name'], how='inner')
        merged['retail_price'] = merged['retail_price'].apply(clean_price)

        def normalize(row):
            div = extract_kg_unit(row['unit'])
            return pd.Series([clean_price(row[c]) for c in ['dpr1', 'dpr3', 'dpr4', 'dpr5', 'dpr6']]) / (
                [1, 1, 1, div, div] if div > 1 else 1)

        merged[['p_now', 'p_week', 'p_2week', 'p_month', 'p_year']] = merged.apply(normalize, axis=1)
        merged = merged[(merged['p_now'] > 0) & (merged['retail_price'] > 0)]

        merged['품목'] = merged['item_name'];
        merged['품종'] = merged['kind_name'];
        merged['단위'] = merged['unit']
        merged['도매가격(매입)'] = merged['p_now'];
        merged['소매가격(시중)'] = merged['retail_price']
        merged['1달전'] = merged['p_month'];
        merged['1년전'] = merged['p_year'];
        merged['2주전'] = merged['p_2week'];
        merged['1주일전'] = merged['p_week']
        merged['가격차이(마진)'] = merged['소매가격(시중)'] - merged['도매가격(매입)']
        merged['마진율(%)'] = round((merged['가격차이(마진)'] / merged['도매가격(매입)']) * 100, 1)

        final_df = merged[['품목', '품종', '단위', '도매가격(매입)', '소매가격(시중)', '가격차이(마진)', '마진율(%)', '1달전', '1년전', '2주전', '1주일전']]
        if not final_df.empty: st.toast(f"📅 {target_date} 데이터 로드 성공!", icon="✅")
        return final_df
    except:
        return pd.DataFrame()


def predict_future_price(row):
    try:
        X = np.array([[-365], [-30], [-14], [-7], [0]])
        y = np.array([row['1년전'], row['1달전'], row['2주전'], row['1주일전'], row['도매가격(매입)']])
        valid = y > 0
        if np.sum(valid) < 2: return "분석 불가 ❓", 0

        model = LinearRegression()
        model.fit(X[valid], y[valid])
        pred = model.predict([[7]])[0]
        slope = model.coef_[0]

        if slope > 5:
            msg = f"🔥 급등 예상"
        elif slope > 0:
            msg = f"📈 완만 상승"
        elif slope < -5:
            msg = f"❄️ 급락 예상"
        elif slope < 0:
            msg = f"📉 완만 하락"
        else:
            msg = "➖ 보합 유지"
        return msg, int(pred)
    except:
        return "오류 ⚠️", 0


# === 딥러닝 이미지 생성 함수 ===
def generate_real_ai_image(item_name, price):
    """
    Stable Diffusion을 사용하여 실제 이미지를 생성합니다.
    """
    # 1. 모델 로드 (캐시된 모델 사용)
    pipe = load_diffusion_model()

    if pipe is None:
        return None, "모델 로드 실패 (인터넷 연결이나 라이브러리를 확인하세요)"

    # 2. 프롬프트 작성 (영어)
    # 흰디(Heendy) 캐릭터 느낌을 내기 위해 'white fluffy dog character' 키워드 사용
    prompt = (
        f"(heendy:1.2) character holding fresh {item_name} vegetable in a mart, "
        f"high quality, 3d render style, bright lighting, "
        f"advertising poster, text '{price} Won' written on a price tag"
    )

    # 부정 프롬프트 (이상한 그림 방지)
    negative_prompt = "low quality, bad anatomy, worst quality, text, watermark, ugly, deformed"

    # 3. 이미지 생성 (GPU가 없으면 시간이 좀 걸립니다)
    # num_inference_steps: 높을수록 고퀄리티지만 느림 (30~50 추천)
    image = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=30,
        height=512,
        width=512
    ).images[0]

    return image, prompt


# === 화면 구성 ===

with st.sidebar:
    st.title("3주차 미니 프로젝트")
    st.markdown("**현대그린푸드 X 현대식품관**")
    menu = st.radio("메뉴를 선택하세요", ["1. 가격 분석 대시보드", "2. AI 홍보물 생성"])
    st.markdown("---")
    st.subheader("조회 날짜 설정")
    search_date = st.date_input("분석할 날짜를 선택하세요", value=datetime.now(), max_value=datetime.now())
    st.caption("※ 주말/공휴일은 데이터가 없을 수 있습니다.")
    st.markdown("---")
    if os.getenv("KAMIS_CERT_KEY"):
        st.success("API Key 로드 완료")
    else:
        st.error(".env 파일 확인 필요")

if menu == "1. 가격 분석 대시보드":
    st.header("농축수산물 가격 비교 & 머신러닝 예측")
    st.write(f"**{search_date.strftime('%Y-%m-%d')}** 기준, 과거 데이터를 기반으로 **선형 회귀(Linear Regression)** 모델이 미래 가격을 예측합니다.")

    if st.button("분석 시작"):
        with st.spinner("데이터 수집 및 머신러닝 분석 중..."):
            df = get_market_data(search_date)
            if not df.empty:
                df = df.sort_values(by='마진율(%)', ascending=False)
                st.dataframe(
                    df.style.format("{:,} 원", subset=['도매가격(매입)', '소매가격(시중)', '1달전', '1년전']).background_gradient(
                        cmap='Reds', subset=['마진율(%)']), use_container_width=True)

                st.subheader("Top 5 전략 품목")
                top5 = df.head(5)
                tabs = st.tabs([f"{i + 1}위 {row['품목']}" for i, row in enumerate(top5.to_dict('records'))])

                for i, tab in enumerate(tabs):
                    with tab:
                        row = top5.iloc[i]
                        msg, pred = predict_future_price(row)

                        col1, col2 = st.columns([1, 2])
                        with col1:
                            st.markdown(f"### **{row['품목']}**")
                            st.metric("현재 매입가", f"{row['도매가격(매입)']:,}원")
                            st.info(f"AI 예측: **{msg}**\n(7일 후 약 {pred:,}원)")
                        with col2:
                            chart_df = pd.DataFrame({
                                'Label': ['1년 전', '1달 전', '2주 전', '1주일 전', '오늘', '7일 후(예측)'],
                                'Order': [-365, -30, -14, -7, 0, 7],
                                'Price': [row['1년전'], row['1달전'], row['2주전'], row['1주일전'], row['도매가격(매입)'], pred]
                            })
                            chart = alt.Chart(chart_df[chart_df['Price'] > 0]).mark_line(point=True).encode(
                                x=alt.X('Label', sort=list(chart_df['Label'])),
                                y=alt.Y('Price', axis=alt.Axis(format=',d', title='가격(원)')),
                                tooltip=['Label', 'Price']
                            ).properties(height=300)
                            st.altair_chart(chart, use_container_width=True)
            else:
                st.error("데이터 없음 (평일 날짜로 변경하세요)")

elif menu == "2. AI 홍보물 생성":
    st.header("🎨 생성형 AI(Deep Learning) 홍보물 제작")
    st.info("Stable Diffusion 모델을 사용하여 고품질 이미지를 생성합니다. (GPU 권장)")

    col1, col2 = st.columns(2)
    with col1:
        input_item = st.text_input("품목 이름", value="배추")
        input_price = st.text_input("판매 가격 (포스터 표시용)", value="3,000")
        generate_btn = st.button("✨ AI 이미지 생성하기")

    with col2:
        if generate_btn:
            with st.spinner("🎨 딥러닝 모델이 그림을 그리고 있습니다... (약 1~2분 소요)"):
                # 진짜 AI 함수 호출
                img, prompt = generate_real_ai_image(input_item, input_price)

                if img:
                    st.image(img, caption=f"AI가 생성한 {input_item} 홍보 포스터", use_container_width=True)
                    st.success("생성 완료! 이미지를 우클릭하여 저장하세요.")
                    with st.expander("사용된 프롬프트(Prompt) 보기"):
                        st.write(prompt)
                else:
                    st.error(prompt)  # 에러 메시지 출력