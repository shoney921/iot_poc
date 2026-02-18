# STT 텍스트 → 디바이스 실행 매핑 기술검증 (PoC) 계획

## Context
STT(Speech-to-Text)로 변환된 사용자 음성 텍스트를 Device Manager에 등록된 장치와 매핑하여 실행(execute)하는 시스템의 PoC를 구축한다. 다양한 방법론을 동일 조건에서 비교 검증하여 최적 방식을 선정한다.

### 핵심 제약사항
- **실행 환경**: 라즈베리파이 (ARM, 제한된 RAM/CPU, GPU 없음)
- **모델 크기**: 7B 이하 (실질적으로 0.5B~3B 권장)
- **응답 지연**: 500ms 이내 (텍스트 입력 → 실행 명령 출력)
- **Device Manager**: Mock 포함하여 함께 구현

---

## 검증 대상 방법론 (5가지)

### 1. Rule-Based (규칙 기반 매칭)
**원리**: 키워드/패턴 매칭으로 디바이스와 액션을 결정

```
입력: "거실 불 꺼줘"
규칙: {키워드: "불", 장소: "거실", 액션: "꺼"} → device: "living_room_light", action: "off"
```

| 항목 | 내용 |
|------|------|
| 구현 방식 | Kiwi 형태소 분석 + 키워드 사전 + 장소/장치/액션 매핑 테이블 |
| 장점 | **RPi에서 <1ms**, 외부 의존 없음, 결과 예측 가능, 디버깅 쉬움 |
| 단점 | 표현 다양성 대응 어려움, 장치 추가 시 규칙도 추가 필요 |
| RPi 적합도 | ★★★★★ (최적) |
| 검증 포인트 | Kiwi RPi 동작 확인, 패턴 커버리지 측정 |

**PoC 구현**:
- 장치 10개, 액션 5종(on/off/up/down/set) 기준
- Kiwi 형태소 분석 → 토큰 추출 → 사전 매칭
- 장소 + 장치 + 액션 3단계 매칭 파이프라인

---

### 2. SLM (Small Language Model) 기반 Intent 추출
**원리**: 경량 LLM에 프롬프트로 디바이스+액션을 JSON 추출

```
입력: "거실 불 꺼줘"
SLM 출력: {"device": "living_room_light", "action": "off", "params": {}}
```

| 항목 | 내용 |
|------|------|
| 구현 방식 | 로컬 SLM (Qwen2.5-0.5B, TinyLlama-1.1B, Phi-3-mini-4k) + 구조화 프롬프트 |
| 장점 | 자연어 다양성 대응, 프롬프트만 수정으로 확장, 파라미터 추출 가능 |
| 단점 | **RPi에서 추론 느릴 수 있음** (0.5B도 수초 가능), 할루시네이션 위험 |
| RPi 적합도 | ★★☆☆☆ (0.5B: 도전적, 1B+: 어려움) |
| 검증 포인트 | **RPi에서 실제 추론 시간 측정이 핵심**, 양자화(Q4) 효과 |

**PoC 구현**:
- 후보 모델: Qwen2.5-0.5B-Q4, TinyLlama-1.1B-Q4
- llama.cpp ARM 빌드로 로컬 추론
- Device registry를 system prompt에 주입
- Function calling 스타일 프롬프트 → JSON 파싱
- **500ms 초과 시 "RPi 부적합" 판정 → 서버 오프로드 대안 검토**

---

### 3. Vector Similarity (임베딩 유사도 검색)
**원리**: 디바이스 설명을 임베딩해두고, 입력 텍스트와 가장 유사한 디바이스를 검색

```
입력 임베딩("거실 불 꺼줘") ↔ 디바이스 임베딩("거실 조명 제어")
→ cosine similarity 0.92 → device: "living_room_light"
```

| 항목 | 내용 |
|------|------|
| 구현 방식 | 경량 임베딩 모델 (all-MiniLM-L6-v2, KoSimCSE-roberta-small) + FAISS |
| 장점 | 유의어/비슷한 표현 자동 대응, 디바이스 추가가 임베딩 추가만으로 가능 |
| 단점 | 액션 추출 별도 필요, 임베딩 추론 비용, threshold 튜닝 |
| RPi 적합도 | ★★★☆☆ (small 모델 사용 시 50~200ms 예상) |
| 검증 포인트 | RPi에서 임베딩 추론 속도, 한국어 유사도 정확도 |

**PoC 구현**:
- 디바이스 20개 등록 (이름 + 별칭 + 설명 + 가능 액션)
- 임베딩 모델: all-MiniLM-L6-v2 (22M params, ONNX 변환)
- FAISS 인메모리 인덱스 (디바이스 수 적으므로 brute-force OK)
- Top-1 검색 + threshold 기반 필터링
- 액션 추출: 별도 키워드 매칭 (Rule 엔진 재활용)

---

### 4. Hybrid: Rule + Vector (규칙 우선 + 벡터 폴백)
**원리**: 1차 규칙 매칭 시도 → 실패/저신뢰 시 벡터 유사도 fallback

```
"거실 불 꺼줘" → Rule 매칭 성공 (confidence 1.0) → 즉시 실행 (<1ms)
"분위기 좀 바꿔줘" → Rule 실패 → Vector 검색 → "거실 무드등" (200ms)
```

| 항목 | 내용 |
|------|------|
| 구현 방식 | 방법 1(Rule) + 방법 3(Vector) 파이프라인 |
| 장점 | 정형 명령은 초고속, 비정형도 대응, **RPi에서 가장 현실적** |
| 단점 | 두 시스템 관리, fallback 기준 설계 필요 |
| RPi 적합도 | ★★★★☆ (대부분 Rule로 처리, 가끔 Vector) |
| 검증 포인트 | fallback 빈도, 전체 파이프라인 평균 지연 |

**PoC 구현**:
- Rule 엔진 매칭 → confidence score 산출
- confidence < threshold → Vector fallback
- 통합 파이프라인 + 단독 방법 대비 성능 비교

---

### 5. Intent Classification (의도 분류 전용 경량 모델)
**원리**: 사전 정의된 intent로 분류하는 경량 분류 모델

```
입력: "거실 불 꺼줘"
분류: intent=LIGHT_OFF, slot={location: "거실"}
```

| 항목 | 내용 |
|------|------|
| 구현 방식 | DistilBERT/TinyBERT 기반 분류기 또는 ONNX 변환된 KcBERT-small |
| 장점 | **빠른 추론 (10~50ms on RPi)**, 높은 정확도, 모델 크기 작음 |
| 단점 | 학습 데이터 필요, 새 intent 추가 시 재학습, 유연성 부족 |
| RPi 적합도 | ★★★★☆ (ONNX 변환 시 매우 빠름) |
| 검증 포인트 | 소량 데이터 성능, ONNX RPi 추론 속도, slot filling 정확도 |

**PoC 구현**:
- Intent 10종 + Slot 3종 (device_type, location, value) 정의
- DistilBERT 기반 intent 분류 + BIO 태깅 slot filling
- 학습 데이터: GPT/Claude로 생성한 합성 데이터 (intent당 100개)
- ONNX Runtime으로 RPi 최적화 추론

---

## 공통 인프라

### Device Registry (디바이스 등록소)
```python
@dataclass
class Device:
    device_id: str          # "living_room_light"
    name: str               # "거실 조명"
    aliases: list[str]      # ["거실 불", "거실 라이트"]
    location: str           # "거실"
    device_type: str        # "light"
    actions: list[str]      # ["on", "off", "dim"]
    description: str        # "거실 천장 조명, 밝기 조절 가능"
```

### Mock Device Manager
```python
class DeviceManager:
    def register(device: Device) -> None
    def get_device(device_id: str) -> Device
    def list_devices() -> list[Device]
    def execute(device_id: str, action: str, params: dict) -> ExecutionResult
```
- `execute()`는 실제 하드웨어 대신 로그 출력 + 상태 변경 시뮬레이션
- 각 방법론의 출력 포맷을 통일: `CommandResult(device_id, action, params, confidence)`

### 평가 프레임워크
| 지표 | 측정 방법 |
|------|-----------|
| **디바이스 매칭 정확도** | 올바른 device_id 반환 비율 |
| **액션 매칭 정확도** | 올바른 action 반환 비율 |
| **전체 정확도** | device + action 모두 정확한 비율 |
| **지연시간** | 텍스트 입력 → CommandResult 출력 (ms) |
| **메모리 사용량** | 모델 로드 후 RSS (MB) |
| **확장성 점수** | 새 디바이스 추가 시 필요 작업 (정성 평가) |

### 테스트 데이터셋 (100개)
- 정형 명령 50개: "거실 불 켜줘", "에어컨 꺼", "온도 24도로 설정"
- 비정형 명령 30개: "좀 춥다", "어두운데", "시끄러워", "분위기 바꿔"
- 엣지 케이스 20개: "불", 빈 문자열, 장치명 오타, 존재하지 않는 장치

---

## 환경 및 의존성

### Python 환경
```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 핵심 의존성 (최신 안정 버전 기준, 2026-02)
```
# requirements.txt (공통)
kiwipiepy==0.22.2              # 한국어 형태소 분석

# requirements-vector.txt (Vector/Hybrid 엔진용)
sentence-transformers==5.2.2   # 임베딩 모델
faiss-cpu==1.13.2              # 벡터 검색
onnxruntime==1.24.1            # ONNX 추론 (RPi ARM64 지원)

# requirements-slm.txt (SLM 엔진용)
llama-cpp-python==0.3.16       # llama.cpp Python 바인딩

# requirements-intent.txt (Intent Classification 엔진용)
transformers==5.2.0            # HuggingFace Transformers
onnxruntime==1.24.1            # ONNX 추론
```

> **RPi 참고**: onnxruntime 1.24.1은 ARM64(aarch64) 공식 wheel 제공. 32bit RPi는 별도 빌드 필요.

---

## 프로젝트 구조

```
11_jivi_poc/
├── requirements.txt              # 공통 의존성
├── requirements-vector.txt       # Vector 엔진 의존성
├── requirements-slm.txt          # SLM 엔진 의존성
├── requirements-intent.txt       # Intent 엔진 의존성
├── src/
│   ├── core/
│   │   ├── device_registry.py    # Device 정의 + 등록소
│   │   ├── device_manager.py     # Mock Device Manager
│   │   └── models.py             # CommandResult 등 공통 모델
│   ├── engines/
│   │   ├── base.py               # 엔진 인터페이스 (abstract)
│   │   ├── rule_engine.py        # 방법 1: Rule-Based
│   │   ├── slm_engine.py         # 방법 2: SLM
│   │   ├── vector_engine.py      # 방법 3: Vector Similarity
│   │   ├── hybrid_engine.py      # 방법 4: Hybrid
│   │   └── intent_engine.py      # 방법 5: Intent Classification
│   └── utils/
│       └── korean_tokenizer.py   # Kiwi 형태소 분석 래퍼
├── data/
│   ├── devices.json              # 디바이스 정의
│   ├── test_commands.json        # 테스트 데이터셋
│   └── training/                 # Intent 분류 학습 데이터
├── benchmarks/
│   ├── run_benchmark.py          # 전체 벤치마크 실행
│   └── results/                  # 벤치마크 결과 저장
└── tests/
    └── ...
```

---

## 구현 순서

### Phase 1: 공통 기반 구축
- [ ] 프로젝트 초기화 (Python 3.11+, venv)
- [ ] requirements.txt 작성
- [ ] Device Registry + Mock Device Manager 구현
- [ ] 공통 모델 (CommandResult, 엔진 인터페이스) 정의
- [ ] 디바이스 10~20개 JSON 정의
- [ ] 테스트 데이터셋 100개 작성
- [ ] 평가 프레임워크 구현

### Phase 2: 엔진 구현 (우선순위순)
1. [ ] **Rule-Based** — 기준선(baseline), RPi 확실히 동작
2. [ ] **Vector Similarity** — 임베딩 모델 ONNX 변환, FAISS 연동
3. [ ] **Hybrid (Rule+Vector)** — 1+2 조합
4. [ ] **Intent Classification** — 학습 데이터 생성 + 모델 학습 + ONNX
5. [ ] **SLM** — llama.cpp ARM 빌드 + 프롬프트 설계 (500ms 초과 가능성 높음)

### Phase 3: 벤치마크 및 비교
- [ ] 동일 테스트셋 100개로 전 방법론 실행
- [ ] 정확도 / 지연시간 / 메모리 비교표 생성
- [ ] RPi 환경 실측 (가능 시)
- [ ] 최종 방법론 선정 + 근거 정리

---

## 검증 완료 기준
각 방법론에 대해 다음 산출:
1. 정확도 (device / action / 전체) — 100개 테스트셋 기준
2. 평균 응답 시간 (ms) — RPi 기준 or PC 기준 명시
3. 메모리 사용량 (MB)
4. 장단점 요약 + RPi 적합도 판정
5. **최종 추천**: 어떤 방법론(또는 조합)을 프로덕션에 쓸지 근거와 함께 제시
