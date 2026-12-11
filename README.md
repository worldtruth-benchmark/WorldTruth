<h1 align="center">
  <img src="./assets/icons/globe.svg" width="32" height="32" alt="">
  WorldTruth
</h1>

<h3 align="center">Benchmarking Failure Fidelity in Robotic World Models</h3>
<p align="center">WorldMind Team</p>

<p align="center">
  <a href="https://github.com/worldtruth-benchmark/WorldTruth"><img src="./assets/icons/github.svg" width="16" height="16" align="absmiddle" alt=""> GitHub</a> |
  <a href="https://worldtruth-benchmark.github.io/"><img src="./assets/icons/globe.svg" width="16" height="16" align="absmiddle" alt=""> Project Page</a> |
  <a href="https://arxiv.org/abs/2612.11851"><img src="./assets/icons/paper.svg" width="16" height="16" align="absmiddle" alt=""> Paper</a> |
  <a href="https://huggingface.co/worldtruth-benchmark"><img src="./assets/icons/hugging-face.svg" width="16" height="16" align="absmiddle" alt=""> Hugging Face</a> |
  <a href="https://worldtruth-benchmark.github.io/#benchmark-results"><img src="./assets/icons/leaderboard.svg" width="16" height="16" align="absmiddle" alt=""> Live Leaderboard</a>
</p>

<p align="center">
  <a href="https://worldtruth-benchmark.github.io/">
    <img src="https://raw.githubusercontent.com/worldtruth-benchmark/.github/main/profile/assets/worldtruth-teaser.png" width="900" alt="WorldTruth failure taxonomy, construction harness, model baselines, and evaluation framework">
  </a>
</p>

<h3 align="center">
  <em>The robot fails. The world model predicts success.<br>
  Can we trust it?</em>
</h3>

<p align="center">
  <em><strong>WorldTruth</strong> is a benchmark for failure fidelity in robotic world models, powered by an automated multi-agent construction harness. Through iterative programming, simulation, review, and revision, WorldTruth makes failure scenarios <strong>controllable, verifiable, and extensible</strong>, enabling precise failure simulation and systematic evaluation across an expanding range of failure definitions.</em>
</p>

## 📑 Table of Contents

<p align="center">
  <a href="#abstract">Abstract</a> |
  <a href="#news">News</a> |
  <a href="#release-checklist">Release Checklist</a> |
  <a href="#highlights">Highlights</a> |
  <a href="#leaderboard">Live Leaderboard</a><br>
  <a href="#get-started">Getting Started</a> |
  <a href="#contact">Contact</a> |
  <a href="#citation">Citation</a> |
  <a href="#contributors">Contributors</a>
</p>

<a name="abstract"></a>

## 📝 Abstract

<p align="justify">
  Robotic world models simulate action consequences for planning and policy evaluation. When they simulate successful outcomes for failed robot actions, this success hallucination obscures risks and leads to overly optimistic policy assessments. To address this problem, we introduce a benchmark for evaluating whether world models faithfully simulate robot action failures.
</p>

<p align="justify">
  We propose a failure mode taxonomy comprising approach and localization failures, contact and grasping failures, motion and bimanual coordination failures, and placement failures. Scenarios cover object handling, bimanual manipulation, and other tabletop operations. Building on this taxonomy, an agent-driven harness constructs and reviews robot executions through iterative task-program refinement, yielding a benchmark of 506 task-specific failure-mode templates.
</p>

<p align="justify">
  We then establish an evaluation framework covering visual fidelity, temporal stability, action consistency, physical consistency, and failure-event consistency. We evaluate text-conditioned and action-conditioned world models on our benchmark alongside successful scenarios for comparison, and analyze the limitations of existing world models.
</p>

<a name="news"></a>

## 📰 News

- **Dec 11, 2026** · Released the evaluation code for both tracks.
- **Dec 9, 2026** · Published the [WorldTruth paper](https://arxiv.org/abs/2612.11851) on arXiv.
- **Dec 8, 2026** · Published the [Track A challenge dataset](https://huggingface.co/datasets/worldtruth-benchmark/WorldTruth-Challenge) on Hugging Face.
- **Dec 4, 2026** · Launched the [project page and leaderboard](https://worldtruth-benchmark.github.io/).

<a name="release-checklist"></a>

## 📦 Release Checklist

- [x] [Paper (arXiv)](https://arxiv.org/abs/2612.11851)
- [x] [Project Page](https://worldtruth-benchmark.github.io/)
- [x] [Live Leaderboard](https://worldtruth-benchmark.github.io/#benchmark-results)
- [x] [Hugging Face Dataset](https://huggingface.co/datasets/worldtruth-benchmark/WorldTruth-Challenge)
- [x] [Evaluation Code](worldtruth/evaluation/)
- [ ] Construction Harness
- [ ] Review UI

<a name="highlights"></a>

## ✨ Highlights

- **Benchmark Scale.** 506 executable and reusable failure templates covering 50 manipulation tasks and 14 failure modes.
- **Controllable Failures.** Precisely construct specified failures across different manipulation stages and mechanisms.
- **Verifiable Failures.** Recorded executions undergo independent agent review and human verification to confirm target failures and subsequent robot actions.
- **Extensible Construction.** An automated multi-agent harness supports continuous expansion through new failure definitions and reusable simulation programs.
- **Failure Fidelity Metrics.** Five newly defined agent-driven metrics assess action consistency, physical consistency, and failure-event consistency.
- **Dual Evaluation Tracks.** Systematically evaluate both action-conditioned and text-conditioned world models.

[Explore failure cases](https://worldtruth-benchmark.github.io/#explore) to see how predictions compare with reference videos.

<a name="leaderboard"></a>

## 🏆 Live Leaderboard

<p align="center">
  <a href="https://worldtruth-benchmark.github.io/#benchmark-results">
    <img src="./assets/leaderboard.png" width="900" alt="Top three failure-event preservation scores in Tracks A and T">
  </a>
</p>

<p align="center"><a href="https://worldtruth-benchmark.github.io/#benchmark-results">View the full leaderboard · 15 model configurations</a></p>

<a name="get-started"></a>

## 🚀 Getting Started

Use Python 3.10 or later.

```bash
git clone https://github.com/worldtruth-benchmark/WorldTruth.git
cd WorldTruth
python -m pip install -e .
```

Try the evaluator offline with two synthetic videos and fixed judge responses.

```bash
worldtruth-demo outputs/demo
worldtruth-evaluate outputs/demo/pairs.csv --track A --metrics VAM VSD WPA OPA FEP \
  --judge-responses outputs/demo/judge-responses.json \
  --output outputs/demo/scores.json
```

| Resource | Purpose | Contents |
| --- | --- | --- |
| 🎯 [Challenge Data](https://huggingface.co/datasets/worldtruth-benchmark/WorldTruth-Challenge) | Generate and submit Track A predictions | Initial frames, robot actions, end-effector poses, and [submission guide](https://github.com/worldtruth-benchmark/WorldTruth) |
| 📊 [Evaluation Guide](https://github.com/worldtruth-benchmark/WorldTruth) | Evaluate Track A and Track T predictions | Offline demo, metric definitions, evaluation scripts, and judge prompts |
| 🛠️ [Construction Guide](https://github.com/worldtruth-benchmark/WorldTruth) *(Coming soon)* | Construct and verify failure scenarios | Failure taxonomy, executable templates, construction harness, and review UI |

<a name="contact"></a>

## ✉️ Contact

For questions about WorldTruth or leaderboard submissions, contact Wentao Tan at [tan.wt.lucky@gmail.com](mailto:tan.wt.lucky@gmail.com).

<a name="citation"></a>

## 📖 Citation

```bibtex
@article{worldtruth2026,
  title = {WorldTruth: Benchmarking Failure Fidelity in Robotic World Models},
  author = {{WorldMind Team}},
  year = {2026},
  journal = {arXiv preprint arXiv:2612.11851},
  url = {https://arxiv.org/abs/2612.11851}
}
```

<a name="contributors"></a>

## 🙏 Contributors

Wentao Tan, Lei Zhu, Yang Sun, Zhe Li, Bowen Wang, Zequn Wang, Wenhao Liu, Xuebin Fang, Xin Li, Fengling Li, Heng Tao Shen
