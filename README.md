# 한국어 비속어 채팅 점수 API

공개 데이터와 합법적으로 수집·보유한 댓글을 표준화해 학습하고, 채팅 문장을 `0~1` 유해 점수로 반환하는 API의 출발점입니다. 넥슨 사례처럼 점수 산출과 서비스 조치(경고·가림·신고 검토 등)는 분리했습니다. API는 자동 제재를 하지 않습니다. 반복 입력은 메모리 LRU 캐시에 저장해 재추론을 줄입니다.

## 데이터 준비

Kaggle [Korean Hate Chat Data](https://www.kaggle.com/datasets/tanat05/korean-hate-chat-data/versions/7)는 직접 내려받은 뒤 `data/raw/kaggle/`에 둡니다. Kaggle CLI를 쓰는 경우, Kaggle 계정 설정 후 `kaggle datasets download -d tanat05/korean-hate-chat-data -p data/raw/kaggle --unzip`을 실행할 수 있습니다. 내려받은 CSV의 열을 확인해 `--text-column`과 `--label-column`을 지정하세요. 입력 라벨의 0은 clean, 1/2는 offensive로 매핑합니다. 각 행의 `source`를 제공하면 출처별 분할이 가능하고, 아니면 경로/파일 이름을 출처로 기록합니다.

사진의 보조 데이터 후보(Curse-detection-data, UnSmile, BEEP!, KOLD, K-MHaS, KOTOX)는 라벨 의미와 라이선스가 서로 다릅니다. CSV/TSV로 변환한 뒤 이 프로젝트 표준 `text,label` (`clean`/`offensive`)로 라벨 의미를 검토·매핑해서 추가하세요. 혐오 유형이나 대상 라벨을 이진 비속어 라벨로 무비판적으로 합치지 않습니다. `uncertain` 등 매핑되지 않은 라벨은 학습에서 제외되고 개수가 표시됩니다. 원래 출처/라이선스/취득일을 `source`와 별도 기록으로 보존하세요.

공개 YouTube 영상과 DCInside 게시글 페이지를 읽는 수집기는 `src/collect_comments.py`입니다. Claude에서 실행할 수 있습니다. 페이지가 공개로 접근되지 않거나 차단 응답을 받으면 중단하며 로그인/CAPTCHA/속도 제한을 우회하지 않습니다. 실행 방법과 유의사항은 [Claude 수집 안내](CLAUDE_DATA_HANDOFF.md)를 참고하세요.

## 학습

```bash
python -m pip install -r requirements.txt
python src/train.py --input data/raw/kaggle --text-column 댓글 --label-column label
```

데이터 열 이름에 맞춰 인자를 바꿉니다. 이 기본 버전은 지연이 낮은 문자 n-gram TF-IDF와 Logistic Regression을 사용합니다. 테스트 분할 성능이 실제 온라인 성능을 보장하지 않으므로 macro-F1, 클래스별 precision/recall, 출처별 평가를 검토하세요. 전체 데이터셋을 `data/raw/`에 놓고 입력 경로로 주면 합쳐 학습합니다. 결과물은 `data/processed/merged.csv`, `artifacts/model.joblib`, `artifacts/metrics.json`, `artifacts/report.txt`입니다.

## 점수 API

```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

`POST /v1/score` JSON 요청 예: `{"text":"채팅 문장"}`. 응답은 `{"score":0.82,"cached":false}`이며 점수는 `offensive` 클래스 확률입니다. 같은 정규화 문장은 최대 10,000개까지 프로세스 메모리 캐시에 저장됩니다. `SCORE_CACHE_SIZE`로 크기를 조정할 수 있습니다. `/health`는 모델 로딩 및 캐시 항목 수를 확인합니다.

게임/서비스 서버는 운영 정책과 임계값을 별도로 정해 점수에 따른 후속 조치를 결정하세요. 확률은 곧바로 제재 강도나 확정 판정이 아닙니다. 실제 도입 전 threshold별 오탐/미탐을 검토하고, 인용·반박·중립적 집단 언급을 포함한 평가셋을 점검하세요. 식별자와 원문을 불필요하게 보관하지 마세요.

## 자모 CNN 학습 (현재 `artifacts/model.joblib`)

```powershell
python -m src.train_cnn --epochs 3
```

입력은 `data/raw/kaggle/data.tsv`와 `data/raw/annotated/`의 라벨 댓글입니다. 한글을 자모로 분해해 소형 1D CNN에 넣습니다. 성능은 `artifacts/report.txt`, `artifacts/metrics.json`에 있습니다. 캐글 데이터는 CC BY-NC-SA 4.0이므로 이 모델은 비영리 연구 목적으로만 사용하고 출처(tanat05/korean-hate-chat-data v7)를 밝혀야 합니다. `python src/train.py`를 실행하면 같은 모델 파일을 덮어씁니다.

`src/hard_rules.py`는 '존나' 계열을 offensive로 맞추고, '시발점'·'새끼 강아지' 같은 오탐 방지 예문을 더합니다. 규칙을 바꾸면 `python -m src.hard_rules`로 예문을 다시 만든 뒤 재학습하세요.

## 게임 서버 연동

텍스트만 판정합니다. 이미지, 음성, 스크린샷 속 글자는 처리하지 않으며, 이모지처럼 문자 목록에 없는 글자는 모두 '알 수 없는 문자'로 취급합니다.

```text
플레이어 채팅 → 게임 서버 → POST /v1/score → 모델 서버(정규화 → 캐시 → 자모 분해 → CNN) → score → 게임 서버가 조치 결정
```

게임 클라이언트가 아니라 게임 서버가 모델 서버를 호출합니다.

### 요청과 응답

| 항목 | 내용 |
|---|---|
| 점수 | `POST /v1/score`, 요청 `{"text": "채팅 문장"}` (UTF-8 JSON, 1~2000자) |
| 응답 | `{"score": 0.0~1.0, "cached": true/false}` |
| 상태 확인 | `GET /health` |
| 422 | 빈 값, 공백만, 2000자 초과, 형식 오류 |
| 503 | 모델이 로딩되지 않음 |

모델 파일(`artifacts/model.joblib`)은 저장소에 없습니다. 따로 전달받거나 직접 학습해야 하며, `joblib` 파일은 불러올 때 코드가 실행될 수 있으므로 믿을 수 있는 출처의 파일만 사용하세요. 모델은 서버 시작 때 한 번 읽으므로 교체하면 재시작합니다.

### 게임 서버 예시 (Python)

```python
import requests

session = requests.Session()  # 연결 재사용


def score_chat(text):
    try:
        r = session.post("http://127.0.0.1:8000/v1/score", json={"text": text[:2000]}, timeout=0.2)
        r.raise_for_status()
        return r.json()["score"]
    except requests.RequestException:
        return None  # 모델 서버 장애 시에도 채팅은 멈추지 않음


def on_chat(player, text):
    score = score_chat(text)
    if score is not None and score >= 0.95:
        hide_message(player, text)  # 게임 쪽에서 구현
        return
    if score is not None and score >= 0.77:
        queue_for_review(player, text)  # 게임 쪽에서 구현
    broadcast(player, text)  # 게임 쪽에서 구현
```

0.77은 현재 모델의 검증 데이터에서 고른 값이고 0.95는 예시용 임의 값입니다. 재학습하면 `artifacts/report.txt`의 기준값을 확인하고, 오탐 비용에 맞춰 조정하세요.

| 방식 | 동작 | 장단점 |
|---|---|---|
| 전송 전 검사 | 점수를 받은 뒤 채팅 전달 | 욕설이 노출되지 않지만 모델 서버 지연이 더해짐 |
| 전송 후 검사 | 먼저 전달하고 나중에 가림·기록 | 지연이 없지만 잠깐 노출됨 |

개발 PC(CPU) 안에서 한 건씩 요청했을 때 응답 중간값은 약 3.5ms였습니다. 운영 환경에서는 다시 측정하세요.

### 운영 전 확인

- 예시의 `127.0.0.1`은 같은 장비에서만 접속됩니다. API에 인증이 없으므로 서버를 분리하면 내부망에만 열고 인증을 추가하세요.
- 메시지 한 건만 판정합니다. 앞뒤 문맥이나 나눠 친 욕설은 판단하지 못합니다.
- 오탐과 미탐이 있습니다(예: "지하철 시발역이라 앉아서 감"을 욕설로 판정). 점수만으로 계정을 제재하지 마세요.
- 캐글 데이터(CC BY-NC-SA 4.0)로 학습한 모델은 상업용 서비스에 사용할 수 없습니다.
