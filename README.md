# FocusBuddy Backend

실시간 영상 기반 학습 집중도(Concentration) 감지 시스템의 백엔드 서버입니다. 웹캠/강의 영상 프레임을 전송하면 객체 탐지, 얼굴 랜드마크, 감정, 세그멘테이션을 병렬 처리하여 현재 집중 상태(concentrated / spacing_out / sleepy / distracted / away)를 판단하고 WebSocket 이벤트로 제공합니다.

## 핵심 개념 요약
- 단일 파이프라인(ConcentrationPipeline)이 입력 프레임을 여러 Worker에게 비동기/병렬 처리
- 각 Worker는 자체 스레드 + 큐를 사용하여 Python GIL 영향 최소화
- Object Detection(사람/휴대폰) → 얼굴 중심 여부로 후속 단계 조건부 실행
- FaceMesh(눈 EAR, 얼굴 가려짐, 하품) + Emotion + Segment(이전 프레임 대비 움직임) 병렬 처리
- ConcentrationAnalyzer가 최근 N프레임(Deque) 윈도우를 이용해 우선순위 규칙 기반 상태 결정
- WebSocket은 ‘집중 깨짐’ 이벤트(비집중 상태)만 쿨다운(기본 120초) 후 전송

## 파일 구조
```
backend/
├─ models/
│  └─ efficientdet_lite2.tflite              # EfficientDet Lite2 INT8 모델 (사람/휴대폰 탐지)
├─ page/                                     # 데모용 정적 프론트엔드 HTML
│  ├─ index.html
│  ├─ lecture.html
│  └─ statistics.html
├─ src/
│  ├─ main.py                               # FastAPI 앱 & REST + WebSocket 엔드포인트
│  ├─ pipeline.py                           # 파이프라인 orchestrator
│  ├─ analyzer.py                           # 집중도 판단 로직(버퍼 기반)
│  ├─ schemas.py                            # Pydantic 모델 & 내부 dataclass 정의
│  ├─ worker.py (미사용/legacy?)
│  ├─ workers/
│  │  ├─ base.py                            # 공통 Worker 추상 클래스 (스레드 + async submit)
│  │  ├─ object_detection.py                # 사람/휴대폰 탐지 (EfficientDet / Holistic fallback)
│  │  ├─ face_mesh.py                       # 얼굴 랜드마크 (EAR, 하품, 가려짐)
│  │  ├─ emotion.py                         # 감정 (FER 라이브러리 또는 Haar fallback)
│  │  └─ segment.py                         # Selfie Segmentation 기반 움직임 계산
├─ tests/
│  └─ test_websocket_client.py              # WebSocket 데모/테스트 클라이언트
└─ README.md
```

## 주요 기능
1. REST 단일 프레임 분석(`/concentrate-rate`): 업로드된 이미지 1장에 대해 집중 상태 반환
2. WebSocket 실시간 스트림(`/ws/concentrate`): base64 인코딩된 JPEG 프레임 연속 수신 → 비집중 이벤트 발생 시 JSON 송신
3. 객체 탐지: 사람 존재 및 중심 여부, 휴대폰 사용 감지
4. 얼굴 분석: EAR(Eye Aspect Ratio), 얼굴 가려짐 비율(감지된 랜드마크 수 기반), 하품 여부(입 벌림 비율)
5. 감정 분석: FER 라이브러리가 있으면 정밀 감정 + confidence, 없으면 ‘neutral’ + 간단 얼굴 유무 confidence
6. 움직임 분석: 이전 세그멘테이션 마스크와 IoU 비교로 프레임 사이 변화량(0=정지, 1=완전변화)
7. 집중도 판단 규칙(우선순위 높은 순): away > distracted > sleepy > spacing_out > concentrated
   - away: 사람 미탐지
   - distracted: 휴대폰 탐지
   - sleepy: (얼굴 가려짐, 하품, 최근 EAR 하락) 종합 sleepy_score > 임계
   - spacing_out: 연속 5프레임 거의 동일한 정지(stillness) 패턴
   - 그 외는 concentrated

## 기술 스택
- Python 3.12 (권장)
- FastAPI / Uvicorn: 비동기 REST & WebSocket 서버
- Mediapipe Tasks & Solutions: EfficientDet Lite2, FaceMesh, Selfie Segmentation
- OpenCV (cv2): 이미징 처리, 인코딩/디코딩
- FER (선택): 감정 분석 (미설치 시 fallback 동작)
- NumPy: 수치 계산
- Pillow: 업로드 이미지 처리
- WebSockets (tests): 클라이언트 테스트
- Frontend Demo: 순수 HTML/CSS/JS + Chart.js + Tailwind (분석 결과 시각화)

## 설치 및 환경 구성
Apple Silicon(M2 등) 기준 예시입니다.

### 1. 가상환경 생성
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 2. 필수 패키지 설치 (호환 버전 권장)
NumPy 2.x와 일부 OpenCV wheel, Mediapipe 조합에서 충돌이 발생할 수 있으므로 안정적인 묶음을 사용합니다.
```bash
pip install "numpy<2" opencv-python==4.9.0.80 mediapipe==0.10.21 protobuf==4.25.3 fastapi uvicorn[standard] pillow
# 선택: FER (감정 탐지 고급)
pip install fer
```
TensorFlow 직접 사용은 현재 코드 경로(object_detection.py)에서는 필요하지 않고 Mediapipe Tasks(TFLite 내장)를 사용합니다.

### 3. 실행
```bash
uvicorn src.main:app --reload
```
서버: http://127.0.0.1:8000

### 4. 테스트 WebSocket 클라이언트
```bash
python tests/test_websocket_client.py --url ws://localhost:8000/ws/concentrate
```
‘q’ 키로 종료.

## API 사용법
### 1) Health
`GET /` → {"message": "Concentration Detection API"}

### 2) 단일 프레임 분석
`POST /concentrate-rate`
- Form-Data: frame (파일)
- Response 예:
```json
{
  "is_concentrated": true,
  "status": "concentrated"
}
```

### 3) WebSocket `/ws/concentrate`
프레임 전송 형식: `data:image/jpeg;base64,<BASE64>` 문자열.
서버는 비집중 상태 발생 시 (쿨다운 120초 경과 후) 응답 JSON 송신:
```json
{
  "is_concentrated": false,
  "status": "sleepy" | "spacing_out" | "distracted" | "away"
}
```
집중 상태는 이벤트를 보내지 않음(네트워크 절약 & 알림 최소화).

## 파이프라인 아키텍처 상세
```
Incoming Frame
   │
   ▼
ObjectDetectionWorker (사람/휴대폰, 중심 여부)
   │  └─ 사람 X → early return (person_detected False)
   │
   └─ 사람 & 중심 O → 병렬 분기 (asyncio.gather)
         ├─ FaceMeshWorker (EAR, landmarks, yawn, occlusion)
         ├─ EmotionWorker (감정/신뢰도)
         └─ SegmentWorker (세그멘테이션 마스크 → movement)
   │
   ▼
ConcentrationAnalyzer (최근 N=50 프레임 윈도우 평가)
   │
   ▼
Status 결정 + WebSocket 이벤트 (쿨다운 적용)
```

### Worker 설계
- `BaseWorker`: 스레드 하나 + Queue → `_process` 호출을 스레드에서 처리, `async submit()`은 Future로 대기
- 초기화 작업(`_initialize_model`)도 워커 스레드 내에서 수행하여 메인 이벤트 루프 블로킹 최소화
- Mediapipe / FER 등 C++ 바인딩 연산을 GIL 해제 구간에서 실행 → 동시성 개선

### Analyzer 로직 (간단 수식)
- Sleepy:
  - `sleepy_score = face_occluded * 0.2 + (yawn ? 0.5 : 0) + recent_ear_drop * 0.5`
  - 최근 30프레임 EAR 하락 평균(recent_ear_sum)
  - `sleepy_score > SLEEPY_THRESHOLD` → sleepy
- Spacing Out:
  - `stillness = 1 - movement`
  - 최근 프레임에서 연속 5회 stillness 값이 거의 동일(TOL=1e-3) → spacing_out
- 그 외 우선순위 규칙 적용.

## 모델 & 지표
| 모듈 | 기능 | 지표/출력 |
|------|------|-----------|
| EfficientDet Lite2 | 사람/휴대폰 탐지 | bbox, person_in_center |
| Face Mesh | 468 랜드마크 | EAR, 가려짐 비율, 하품 여부 |
| Selfie Segmentation | 사람 마스크 | movement (1 - IoU) |
| Emotion (FER) | 감정 분류 | emotion, confidence |

## 프론트엔드 데모(page/)
- `index.html`: 주간 집중 점수/타임라인/통계 대시보드 (모의 데이터)
- `lecture.html`: 강의 영상 + 집중 이벤트 기반 인터랙션(알람, 미니게임, 퀴즈, 재시작)
- `statistics.html`: 하루 집중 결과 시각화 (차트)

## 성능 및 최적화 포인트
- Object Detection → 후속 단계 조건부 실행으로 불필요한 FaceMesh/Emotion/Segment 계산 절약
- 스레드 기반 Worker: CPU 바운드 / C++ 확장 처리 비동기화
- Movement 계산: 단순 비트마스크 IoU로 O(n) 픽셀 연산 최소화
- WebSocket 이벤트 쿨다운: 네트워크/클라이언트 알림 폭주 방지

## 보안/프라이버시 고려 (향후 확장)
- 현재 프레임 메모리 내 처리 후 폐기(지속 저장 없음)
- 향후: 민감 데이터 마스킹, 전송 암호화(HTTPS/WSS), 세션 토큰 인증 필요

## 트러블슈팅
| 증상 | 원인 | 해결 |
|------|------|------|
| `ImportError: numpy.core.multiarray failed to import` | OpenCV wheel이 NumPy 1.x로 컴파일, NumPy 2.x 설치 | `pip install "numpy<2" opencv-python==4.9.0.80` 재설치 |
| Mediapipe protobuf 충돌 | mediapipe==0.10.21 은 `protobuf<5` 필요, 6.x 설치됨 | `pip install protobuf==4.25.3` 후 Mediapipe 재설치 |
| FER 미설치 시 감정 항상 neutral | fer 라이브러리 누락 | `pip install fer` |
| GPU 사용 안 됨 (Metal delegate 미표시) | TFLite delegate 미지정 또는 미지원 | Mediapipe Tasks는 내부 최적화; 별도 GPU 필요 시 커스텀 delegate 코드 추가 검토 |
| WebSocket 이벤트 너무 많음 | 쿨다운 비활성/너무 짧음 | `EVENT_COOLDOWN_SECONDS` 조정 |
| 낮은 FPS | 과도한 resolution, 모델 지연 | 입력 프레임 크기 축소(640x480), FER 비활성화, 스레드 수 조정 |

## 향후 개선 아이디어
- Spacing Out 정량화 고도화 (분산/스펙트럼 분석)
- Sleepy 검출에 블링크 빈도 + PERCLOS 추가
- Emotion 멀티레이블/Temporal smoothing
- 모델 온디바이스 GPU(Metal) delegate 명시 적용
- Prometheus 지표/로깅(상태 전환 카운트, 처리 지연) 지원
- CI 테스트: 샘플 프레임 픽스처 + 상태 예측 단위 테스트 추가

## 빠른 시작 체크리스트
1. 가상환경 & 패키지 설치
2. `uvicorn src.main:app --reload` 실행
3. WebSocket 테스트 스크립트 실행
4. Frontend `page/lecture.html` 로컬에서 열어 base64 캡처 코드 연동 (추가 JS 필요)

## 라이선스
프로젝트 내부 모델(EfficientDet Lite2)은 Google Mediapipe 배포 정책을 따릅니다. FER 라이브러리는 해당 라이브러리 라이선스를 참고하세요. (정식 라이선스 표기는 추후 추가 필요)

---
문의/개선 제안은 이 README 하단에 이슈 형식으로 정리(레포 공개 시)하거나 별도 문서로 확장하세요.

