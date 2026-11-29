"""검출 모델을 5종(car·motorcycle·pedestrian·bus·truck)으로 미세조정한다. 검출 고도화 단계(기술서 4.2, 11.19~25)에서 쓴다.
학습·검증은 영상 단위로 나누고, 시험 영상은 쓰지 않는다. 설정은 v2(docs/weights.md)와 같다: 50에폭, batch 2(RTX 5060 8GB), seed 0.

입력: YOLO 형식 data.yaml(레포 밖 박스 라벨 폴더), 시작 가중치
출력: runs/detect/<name>/weights/best.pt → weights/det_{모델}_v{번호}_{YYMMDD}.pt 로 이름을 바꾸고 docs/weights.md에 기록
"""
import argparse

import yaml
from ultralytics import YOLO


def train(data: str, model: str, epochs: int, batch: int, name: str, config: str = "configs/detect.yaml") -> None:
    with open(config, encoding="utf-8") as f:
        imgsz = yaml.safe_load(f)["imgsz"]  # 추론과 같은 크기로 학습한다
    YOLO(model).train(data=data, epochs=epochs, imgsz=imgsz, batch=batch, name=name, device=0, workers=4, seed=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="검출 모델 미세조정")
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", default="yolo26s.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--name", default="ft")
    args = parser.parse_args()
    train(args.data, args.model, args.epochs, args.batch, args.name)


if __name__ == "__main__":  # Windows에서 데이터 로더 프로세스가 이 파일을 다시 불러오므로 필요하다
    main()
