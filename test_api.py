import requests
import os
import json
from dotenv import load_dotenv
from datetime import datetime, timedelta

# 1. .env 파일에서 API 키 로드
# (같은 폴더에 있는 .env 파일을 찾아서 읽어옵니다.)
load_dotenv()


def test_kamis_api():
    print("--- KAMIS API 테스트 시작 ---")

    # 2. API 키 가져오기
    api_key = os.getenv("KAMIS_CERT_KEY")
    api_id = os.getenv("KAMIS_CERT_ID")

    # 키가 없으면 경고하고 종료
    if not api_key or not api_id:
        print("❌ 오류: .env 파일에서 API 키를 찾을 수 없습니다.")
        return

    # 3. 요청할 날짜 설정 (오늘 날짜)
    # 주말에는 데이터가 없을 수 있으므로, 데이터가 안 나오면 날짜를 평일로 바꿔보세요.
    today = datetime.now().strftime("%Y-%m-%d")
    # 예: 특정 날짜로 테스트하고 싶다면 아래 주석을 풀고 날짜를 적으세요.
    today = "2025-11-28"

    print(f"📅 요청 날짜: {today}")

    # 4. API 요청 주소 및 파라미터 설정
    # (배추, 무 등이 포함된 '채소류(200)'의 '소매(01)' 가격을 요청합니다.)
    url = "http://www.kamis.or.kr/service/price/xml.do"
    params = {
        "action": "dailyPriceByCategoryList",  # 부류별 일별 가격 목록
        "p_product_cls_code": "02",  # 01: 소매, 02: 도매
        "p_regday": today,  # 조회 날짜
        "p_convert_kg_yn": "Y",  # kg 단위 환산 여부
        "p_item_category_code": "200",  # 200: 채소류
        "p_cert_key": api_key,  # 인증 키
        "p_cert_id": api_id,  # 요청자 ID
        "p_returntype": "json"  # JSON 형식으로 응답받기
    }

    try:
        # 5. 실제 API 호출 (Request)
        print(f"📡 서버로 데이터 요청 중... (URL: {url})")
        response = requests.get(url, params=params)

        # 6. 응답 상태 확인
        print(f"✅ 응답 상태 코드: {response.status_code}")

        if response.status_code == 200:
            # JSON 데이터로 변환
            data = response.json()

            # 7. 결과 출력 (보기 좋게 정렬)
            # ensure_ascii=False는 한글이 깨지지 않게 해줍니다.
            print("\n--- [응답 데이터 (Raw JSON)] ---")
            print(json.dumps(data, indent=4, ensure_ascii=False))

            # 데이터가 비어있는지 확인해주는 친절한 메시지
            if isinstance(data, dict) and "data" in data:
                # data가 리스트인지 딕셔너리인지 확인 (KAMIS는 상황따라 다름)
                if isinstance(data["data"], list):
                    print("\n⚠️ 데이터 필드가 비어있습니다. (휴일이거나 해당 날짜 데이터 없음)")
                else:
                    print("\n🎉 데이터가 정상적으로 들어왔습니다!")

        else:
            print("❌ 서버 통신 실패")

    except Exception as e:
        print(f"❌ 에러 발생: {e}")


if __name__ == "__main__":
    test_kamis_api()