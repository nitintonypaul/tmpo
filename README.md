# TMPO: Bespoke Work-Rest Scheduling Using Machine Learning

TMPO plans when a person should work and when they should rest, so a study session is spent on productive time rather than on fatigued, mistake-prone time. It builds a personalized schedule from a fatigue model and a learned value of accuracy, and solves for the best work/rest sequence with a Bellman recursion (a Markov decision process).

*MECLABS 2026, Software Track (AI/ML). Solo project.*

## The idea

- **Fatigue dynamics.** Fatigue has two parts: *recoverable* fatigue (RF), which drops during rest, and *unrecoverable* fatigue (UF), which only grows within a session. The structure follows Matthews et al. (2023, *Cognition*), building on Müller et al. (2021, *Nature Communications*).
- **Mistakes as a Poisson process (our addition).** While working, mistakes arrive at a rate that, we assume, grows with total fatigue, λ(F) = λ₀·e^(cF). This links fatigue directly to performance.
- **Reward learned from data.** A gradient-boosting model predicts the accuracy a student will reach in their next session, given the current session's time, mistakes and attempts and the student's recent accuracy.
- **Optimal schedule.** The work/rest decision at each minute is chosen by solving a Bellman equation over fatigue state, with a small switching cost so the policy doesn't flip between work and rest.
- **Personalization.** Model parameters are estimated per user with a short calibration task and a Kalman filter that tracks them over time. When the policy would only choose rest from then on, TMPO recommends ending the session.

The model covers a single session and does not model sleep or recovery across days.

### Reward model results

Trained on EdNet-KT1 (Choi et al., 2020) with student-wise train/validation/test splits, so test students are never seen in training. The target is **next-session accuracy**, because the TOEIC score labels are not publicly released.

| Model | Held-out R² |
|---|---|
| Mean baseline | −0.03 |
| MLP on (time, mistakes) | 0.03 |
| MLP on (time, mistakes, attempts) | 0.12 |
| Predict from this session's accuracy only | 0.14 |
| **Gradient boosting + student history (current)** | **≈ 0.24–0.27** |

## Limitations

- EdNet has no fatigue ratings, so fatigue parameters come from the published model and per-user calibration rather than from this dataset.
- The reward is a proxy (next-session accuracy), not an exam score.
- Whether the schedule beats common rules such as Pomodoro will be tested in simulation. No study has compared an optimized schedule with self-paced studying.

## References

- Matthews et al. (2023). *Cognition*, 240, 105603.
- Müller et al. (2021). *Nature Communications*, 12.
- Choi et al. (2020). *EdNet: A Large-Scale Hierarchical Dataset in Education.* arXiv:1912.03072. License CC BY-NC 4.0.