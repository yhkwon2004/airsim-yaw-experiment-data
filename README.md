# AirSim 전방 카메라 요각 증분 실험

AirSimNH DemoMapOptimized의 가상 주행 장면에서 수집한 좌우 RGB 이미지, 카메라 시각·위치·요각, 학습 가중치와 최종 확인 결과다. RGB 추론은 왼쪽 영상만 사용했다. 데이터는 촬영 위치·시간이 통제된 단일 시뮬레이션 환경에서 수집했다.

| 경로 | 역할 | 좌우 RGB 쌍 |
| --- | --- | ---: |
| `data/stereo-capture/` | 최초 수집, 학습 1–4, 검증 5–6, 1차 시험 7–8 | 1,536 |
| `data/neural-test-capture/` | 추가 개발, 설정 선택용 위치 12–16 | 960 |
| `data/neural-external-capture/` | 동일 지도 추가 확인, 위치 17–21 | 960 |
| `data/neural-results/` | 1차 비교 모델 결과와 체크포인트 | |
| `data/neural-final/` | 8개 모델 × 5개 교란 × 920개 전이의 예측과 지표 | |

각 수집 폴더의 `capture.json`에는 수집 설정, `manifest.csv`에는 상대 PNG 경로와 SHA-256이 있다. `left_time_ns`와 `right_time_ns`는 AirSim 이미지 응답 시각이다. 최종 `predictions.csv`의 분석 키는 `method, condition, episode, frame`이며 `true_deg`와 `yaw_deg`는 도 단위, `latency_ns`는 나노초 단위다.

## 실행

Python 3.12에 `requirements.txt`의 패키지를 설치한다. 배포된 가중치와 개발에서 고정된 최종 설정으로 확인 수집을 평가하려면 먼저 `data/neural-final/`의 `fast_gru.pt`와 `selection.json`을 새 출력 폴더에 복사하고 다음 명령을 실행한다.

```powershell
python fast_rnd.py --original data/stereo-capture --development data/neural-test-capture --trial data/neural-results --capture data/neural-external-capture --out rerun
```

재실행에서는 각도·상태를 비교하고, 지연은 실행 장치의 별도 측정값으로 취급한다. 확인 위치 17–21은 새 문턱이나 모델을 선택할 때 사용하지 않는다.

## 심사 대응 검증

`audit/results/`에는 동결 로그 재계산과 별도 개발 재생·합성 진단의 결과가 있다. `audit_metrics.json`은 6,912개의 PNG를 manifest의 SHA-256과 대조하고, 최종 예측 36,800개에서 제한·보류 비용 지표, 일반 MAE, 복구 구간과 짝지은 구간을 계산한다. `audit_geometry.json`의 합성 3차원 대응점과 개발 위치 실험은 기존 최종 시험과 구분한다.

```powershell
python audit/audit_metrics.py --root . --out audit_metrics.json
python audit/audit_geometry.py --root . --out audit_geometry.json
```
