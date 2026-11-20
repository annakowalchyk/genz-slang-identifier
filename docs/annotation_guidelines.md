# Annotation guidelines — working draft

## Unit of analysis

Label one complete sentence/comment as `1` if it uses a Gen-Z slang expression, otherwise `0`. The team must agree on whether emoji-only usages count and record that decision here before annotation.

## Rules to finalize with the team

1. Use the slang/emoji reference dictionary as guidance, **not** automatic ground truth for every context.
2. Consider the intended **meaning in context**: e.g., literal "fire" need not be slang.
3. Specify handling of quoted slang, negation, sarcasm, emojis, and ambiguous/mixed-language text.
4. Give each annotator the same rules; independently double-label a subset and adjudicate disagreements.
5. Keep original labels, adjudicated labels, and provenance separately for auditing.
6. Remove duplicates and check split contamination before training.

## Dataset fields

Required for training: `text`, `label`. Recommended internal annotation fields: `annotation_id`, `source`, `annotator`, `adjudication_status`, and authorized provenance ID. Do not publish unnecessary personal information.

## Status

**Not yet approved by the team.** Add examples and define every uncertain case before bulk annotation.
