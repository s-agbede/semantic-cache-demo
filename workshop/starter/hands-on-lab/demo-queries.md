# Demo Queries

Use these in order for a presenter-safe semantic cache flow.

## Sequence A: Miss then semantic hit

1. `How many vacation days do employees get?`
2. `How many vacation days are employees entitled to?`

Expected:

- first call: `From LLM`
- second call: typically `From Cache` (if threshold allows)

## Sequence B: Threshold sensitivity

1. Set threshold to `0.92`.
2. Ask: `How many vacation days are employees given?`
3. Set threshold to `0.70`.
4. Ask: `How many vacation days am I entitled to?`

Expected:

- strict threshold: more likely miss
- relaxed threshold: more likely hit

## Sequence C: Programmatic insert

1. `POST /admin/cache/add-entry` with `What is PTO?` -> `PTO means paid time off.`
2. Ask: `What is PTO?`

Expected:

- prompt should be served from cache immediately.

## Sequence D: Live writeback behavior

1. Ask unseen: `What is the bereavement leave policy?`
2. Ask similar: `Can you explain the bereavement leave rules?`

Expected:

- first: LLM response
- second: cache response when similarity crosses threshold (and TODOs are completed)

## Optional UI prompts

- `How many sick leave days do employees get?`
- `Can employees carry over vacation days?`
- `What benefits do employees get?`

## Tips

- Keep prompts short and close in wording when teaching hit/miss.
- Use the same user/session when comparing semantically similar prompts.
- If needed, check phrase similarity with `POST /admin/cache/similarity`.
- Reset workshop state before live demos if needed.
