"""교차로·시간대별 위반율 = 미양보 / (양보 + 미양보)를 Wilson 95% 신뢰구간과 함께 표·그래프로 만든다.
판정 대상이 min_n_reference(configs/eval.yaml, 초기값 30) 미만인 칸은 "참고용"으로 표시한다. 적색 위반율(미정지 / (일시정지 + 미정지))은 따로 집계한다.
시간대는 영상 파일 이름({교차로}_{YYYYMMDD}_{HHMM})에서 읽는다.

입력: outputs/judged/*.csv, data/labels/*.csv (정답 구간 비교용), configs/eval.yaml
출력: outputs/report/yield_rate.csv, outputs/report/yield_rate.png, outputs/report/red_rate.csv(보통 모드)·red_rate_strict.csv(엄격 모드, 2단계 판정이 나온 뒤), 지표 출력
"""
import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 화면 없이 파일로만 저장
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from eval.metrics import bootstrap_ci, kappa, match_events, no_yield_f1, not_stopped_f1, yield_rate_error


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return min(max(center - half, 0.0), p), max(min(center + half, 1.0), p)  # 계산 오차로 0~1이나 p를 벗어나지 않게


def violation_rate(results: pd.Series) -> float:
    """미양보 / (양보 + 미양보). 판정 대상이 없으면 nan."""
    n = results.isin(["yield", "no_yield"]).sum()
    return (results == "no_yield").sum() / n if n else math.nan


def top_slots(table: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    """단속 우선 검토 시간대: 표본이 충분하고(참고용이 아니고) 위반 의심이 한 건이라도 있는 칸 중 위반율 높은 순 n개."""
    return table[(table["note"] == "") & (table["violation_rate"] > 0)].sort_values("violation_rate", ascending=False).head(n)


RED_MODES = {"보통": "stopped", "엄격": "not_stopped"}  # 적색 판정 모드: 경미 정지(stopped_minor)를 무엇으로 세는가 (기술서 3.1)


def apply_red_mode(judged: pd.DataFrame, mode: str = "보통") -> pd.DataFrame:
    """경미 정지를 보통 모드에서는 정지, 엄격 모드에서는 미정지로 바꾼 표. 판정 대상(준수 + 경미 + 미정지)은 두 모드가 같다."""
    if "red_result" not in judged.columns:
        return judged
    return judged.assign(red_result=judged["red_result"].replace("stopped_minor", RED_MODES[mode]))


def rate_table(
    judged: pd.DataFrame, min_n_reference: int, col: str = "ped_result", ok: str = "yield", bad: str = "no_yield"
) -> pd.DataFrame:
    """교차로·시간대별 위반율 표. 기본은 보행자, 적색은 col="red_result", ok="stopped", bad="not_stopped"."""
    rows = []
    for (intersection, slot), g in judged.groupby(["intersection", "slot"]):
        n = int(g[col].isin([ok, bad]).sum())
        k = int((g[col] == bad).sum())
        low, high = wilson_ci(k, n)
        rows.append({
            "intersection": intersection,
            "slot": slot,
            "n_target": n,
            f"n_{bad}": k,
            "violation_rate": k / n if n else math.nan,
            "ci_low": low,
            "ci_high": high,
            "note": "참고용" if n < min_n_reference else "",
        })
    return pd.DataFrame(rows)


def select_clip_events(judged: pd.DataFrame, cfg: dict, red_mode: str = "보통") -> pd.DataFrame:
    """클립을 만들 이벤트 줄(기술서 3.4): 미양보는 모두, 미정지는 우선 시간대 clip_red_slots개에서 시간대마다 최대 clip_red_per_slot개를 시각 순으로 고르게.
    표본이 충분한 시간대가 없으면 미정지가 많은 시간대에서 뽑는다. judged는 모드를 적용하기 전 표이고 줄 번호(index)를 그대로 돌려준다."""
    ped = judged["ped_result"] == "no_yield"
    red = (judged["red_result"] == "not_stopped") & ~ped if "red_result" in judged else ped & False  # 2단계 판정 전에 만든 judged에는 컬럼이 없다
    chosen = list(judged.index[ped])
    if red.any():
        table = rate_table(apply_red_mode(judged, red_mode), cfg["min_n_reference"], "red_result", "stopped", "not_stopped")
        slots = top_slots(table, cfg["clip_red_slots"])
        if slots.empty:
            slots = table[table["n_not_stopped"] > 0].sort_values("n_not_stopped", ascending=False).head(cfg["clip_red_slots"])
        for s in slots.itertuples():
            g = judged[red & (judged["intersection"] == s.intersection) & (judged["slot"] == s.slot)].sort_values("wall_time")
            k = min(len(g), cfg["clip_red_per_slot"])
            chosen += [g.index[i] for i in np.linspace(0, len(g) - 1, k).round().astype(int)]
    return judged.loc[sorted(chosen)]


def has_red_judgment(judged: pd.DataFrame) -> bool:
    """2단계 판정이 한 건이라도 나왔는가. 신호 판정을 돌리지 않은 judged는 전부 signal_unknown 제외라 보고할 것이 없다."""
    return "red_result" in judged.columns and bool(judged["red_result"].isin(["stopped", "not_stopped"]).any())


def plot_rates(table: pd.DataFrame, path: Path) -> None:
    plt.rcParams["font.family"] = "Malgun Gothic"
    t = table.dropna(subset=["violation_rate"])
    x = t["intersection"] + " " + t["slot"]
    yerr = [t["violation_rate"] - t["ci_low"], t["ci_high"] - t["violation_rate"]]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x, t["violation_rate"], yerr=yerr, capsize=4)
    ax.set_ylim(0, 1)
    ax.set_ylabel("위반율 (미양보 ÷ 판정 대상)")
    ax.set_title("교차로·시간대별 보행자 위반율 (Wilson 95% 신뢰구간)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate(judged: pd.DataFrame, labels_dir: str, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """라벨 파일마다 지표를 계산한다. (지표 표, 이중 라벨 kappa 표)를 돌려준다."""
    labels = {
        p.stem: pd.read_csv(p, encoding="utf-8-sig")
        for p in sorted(Path(labels_dir).glob("*.csv"))
        if not p.stem.endswith("_red")
    }
    rows = []
    for gt in labels.values():
        video = gt["video"].iloc[0]
        if video not in judged["video"].values:
            continue  # 아직 판정 결과가 없는 영상의 라벨표
        pairs = match_events(gt, judged, cfg["match_window_s"])
        y_true = [gt.loc[i, "ped_label"] for i, _ in pairs]
        y_pred = [judged.loc[j, "ped_result"] for _, j in pairs]
        # 짝이 하나도 없으면 F1을 계산할 수 없다(재현율 0으로만 남긴다)
        f1 = no_yield_f1(y_true, y_pred) if pairs else math.nan
        ci_low, ci_high = bootstrap_ci(y_true, y_pred, cfg["bootstrap_n"]) if pairs else (math.nan, math.nan)
        row = {
            "video": video,
            "labeler": gt["labeler"].iloc[0],
            "n_label": len(gt),
            "n_reviewed": len(pairs),
            "extraction_recall": len(pairs) / len(gt),
            "no_yield_f1": f1,
            "f1_ci_low": ci_low,
            "f1_ci_high": ci_high,
            "rate_error_pp": yield_rate_error(
                violation_rate(gt["ped_label"]),
                violation_rate(judged.loc[judged["video"] == video, "ped_result"]),
            ),
        }
        if has_red_judgment(judged):
            r_true = [gt.loc[i, "red_label"] for i, _ in pairs]
            r_pred = [judged.loc[j, "red_result"] for _, j in pairs]
            row["not_stopped_f1"] = not_stopped_f1(r_true, r_pred)
            # 짝지어진 라벨에 적색 판정 대상이 없으면 F1이 nan이라 구간도 낼 수 없다
            row["red_f1_ci_low"], row["red_f1_ci_high"] = (
                (math.nan, math.nan)
                if math.isnan(row["not_stopped_f1"])
                else bootstrap_ci(r_true, r_pred, cfg["bootstrap_n"], not_stopped_f1)
            )
        rows.append(row)

    kappa_rows = []
    by_video: dict[str, list[pd.DataFrame]] = {}
    for gt in labels.values():
        by_video.setdefault(gt["video"].iloc[0], []).append(gt)
    for video, pair in by_video.items():
        if len(pair) == 2:
            a, b = pair
            pairs = match_events(a, b, cfg["match_window_s"])
            kappa_rows.append({
                "video": video,
                "n_both": len(pairs),
                "kappa": kappa(
                    [a.loc[i, "ped_label"] for i, _ in pairs],
                    [b.loc[j, "ped_label"] for _, j in pairs],
                ),
            })
    return pd.DataFrame(rows), pd.DataFrame(kappa_rows)


def report(judged_dir: str, labels_dir: str, config: str, out_dir: str = "outputs/report") -> None:
    with open(config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    files = sorted(Path(judged_dir).glob("*.csv"))
    if not files:
        raise SystemExit(f"판정 결과가 없다: {judged_dir} (rules.rule을 먼저 실행한다)")
    judged = pd.concat([pd.read_csv(p, encoding="utf-8-sig") for p in files], ignore_index=True)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table = rate_table(judged, cfg["min_n_reference"])
    table.to_csv(out / "yield_rate.csv", index=False, encoding="utf-8-sig")
    plot_rates(table, out / "yield_rate.png")
    print(table.to_string(index=False))
    for mode, file_name in zip(RED_MODES, ["red_rate.csv", "red_rate_strict.csv"]):
        red = apply_red_mode(judged, mode)
        if has_red_judgment(red):
            red_table = rate_table(red, cfg["min_n_reference"], "red_result", "stopped", "not_stopped")
            red_table.to_csv(out / file_name, index=False, encoding="utf-8-sig")
            print(f"적색 위반율 ({mode} 모드)")
            print(red_table.to_string(index=False))

    metrics, kappas = evaluate(judged, labels_dir, cfg)
    if not metrics.empty:
        print(metrics.to_string(index=False))
    if not kappas.empty:
        print(kappas.to_string(index=False))
        # 기술서 11.1: kappa는 협의 전 두 사람의 라벨로 계산한다
        print("주의: 위 kappa는 지금 라벨 파일로 계산한 값이다. 협의 뒤 라벨이면 1.0에 가깝게 나오므로 보고에 쓰지 않는다.")


def main() -> None:
    parser = argparse.ArgumentParser(description="교차로·시간대별 위반율 보고")
    parser.add_argument("--judged", default="outputs/judged")
    parser.add_argument("--labels", default="data/labels")
    parser.add_argument("--config", default="configs/eval.yaml")
    args = parser.parse_args()
    report(args.judged, args.labels, args.config)


if __name__ == "__main__":
    main()
