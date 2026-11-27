# e003: judgment repeatability and calibration

## Initial diagnostic protocol

This prospective diagnostic measures variability of fresh hosted judgments
under identical inputs and settings, and checks exact replay of their saved
responses. It precedes larger judge calibration and held-out evaluation.
Six tasks cannot establish general annotation reliability or a definitive
ranking of models. No model is selected by this diagnostic alone.

Use the original Who&When release at revision
`f4d2b6da464a826580e59b3a0eae15ea2d642d7c`: 126 algorithm-generated and
58 hand-crafted failed-task records. The attribution target and zero-based
history-step convention follow `zhang2025whowhen`. The release's labels are
human assessments of decisive errors, not verified intervention effects.

The protocol includes three records from each source stratum, selected by
the SHA256 rank of `judge-pilot-v1:` followed by the SHA256 of the stripped
question text. Selection is without replacement across question identities;
matching questions in the two strata belong to one group. The six groups
are reserved from subsequent held-out evaluation. The complete release has
142 distinct question groups.

Remove only the recorded ` (thought)` and ` (-> recipient)` suffixes to
recover the speaker identity; preserve original speakers in the visible
history. Six original records still assign an agent different from the
speaker at the labelled step. Preserve those labels and report the issue;
exclude those records from calibration selection before seeing predictions.
They remain available for a separately reported full-release sensitivity
analysis. No reference labels are repaired.

Each selected record receives ten fresh judgments from each of
`gpt-5.6-sol` and `gpt-6-astra`: 120 requests. Repetition identifiers 0-9
identify distinct recordings; they are not provider sampling seeds. Requests
use the Responses API, medium reasoning, a 4,096-token total output cap,
and an explicit JSON schema. There are no hosted tools. The complete
question and conversation are supplied without the answer, correctness,
mistake-agent, mistake-step or mistake-reason reference fields. The rubric
and schema are fixed in `evaluation.attribution.make_request` before calls.
This is an adapted all-at-once method, not a verbatim replication of the
paper's prompt or of its original judge.

Report exact agent accuracy, exact integer step accuracy, joint accuracy,
inconsistent predicted agent/step pairs, malformed and incomplete responses,
and pairwise disagreement between repetitions on the same task. Missing
predictions count as unsuccessful in accuracy denominators and are reported
separately. The released scorer's substring comparisons are not used for
exact metrics: step 1 does not equal step 10. Any legacy-scorer comparison
must be named separately.

Aggregate repeated judgments within a question. Paired comparisons and
bootstrap intervals resample questions within source strata, carrying all
repetitions and both judges together (`efron1979bootstrap`). There are six
task units, not 120 independent tasks; the small-sample limitation and any
degenerate interval are explicit. Report per-task results alongside any
aggregate. Repeated cached responses do not measure judgment variability.

## Execution and artifacts

The request manifest, source-file hashes, protocol/source hashes and request
hashes are written before requests are dispatched. The initial diagnostic
uses standard processing. Unknown outcomes are never automatically retried.
Fresh responses, usage and provider identifiers are preserved in the
journal. Replay requires the exact saved request/replicate pair and must not
call the network.

Live recording requires the journal's token cap, given with `--cap-tokens`.
The runner checks that the complete manifest fits under the cap before
dispatch. Each attempt reserves its worst-case token count, the request's
UTF-8 byte length plus an 8,192-token framing allowance plus its output cap,
and keeps that reservation when its outcome is unknown; a received response
settles at its reported input and output tokens. Reopening a journal with a
different cap fails.

Generated per-request and aggregate results live in `results/`; the raw
source corpus, request manifest and journal live in ignored `artifacts/`.
The source data and the journal are required to reproduce the analysis.
Live judging additionally requires `OPENAI_API_KEY` in the environment.

Run from the compendium root:

```sh
uv run python -m evaluation.pilot --prepare-only
uv run python -m evaluation.pilot --record --workers 4 --cap-tokens <tokens>
uv run python -m evaluation.pilot
```

The last command replays and regenerates the results. A missing recording
fails replay. The same entry point is exposed as
`python -m experiments.e003-judge-calibration.run`.
