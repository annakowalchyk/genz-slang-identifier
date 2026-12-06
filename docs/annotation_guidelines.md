# Annotation guidelines

## Unit of analysis

Each complete YouTube comment receives one binary label: `1` if it contains Gen-Z slang, and `0` otherwise. The task identifies slang usage in text, not the age or generation of the author.

## Labeling approach

The team manually reviewed comments and discussed ambiguous examples as a group. Labels reflect the meaning of expressions in context rather than automatic dictionary matches. Conventional abbreviations such as BTW were not treated as Gen-Z slang solely because they are abbreviations. Emojis were preserved in the dataset. Emoji-only comments were eligible for label 1 when the annotators judged that the emoji was being used as slang. Emoji presence alone was not sufficient for a positive label.

The following illustrative examples explain the distinction between literal and slang usage; they are not claimed to be actual dataset rows.

| Example | Illustrative label | Reason |
|---|---|---|
| That performance was fire | 1 | Figurative slang expressing approval |
| The house is on fire | 0 | Literal meaning |
| BTW, great video | 0 | Conventional abbreviation without other slang |
| That player is goated | 1 | Slang expressing exceptional ability |
| 💀 (used to express laughter or disbelief) | 1 | Figurative emoji-only slang usage, when supported by context |
| 💀 (used literally to refer to death or a skull) | 0 | Literal emoji usage without slang |
| Thanks for sharing this video | 0 | No slang expression |

## Dataset preparation

The final dataset excludes non-English and unusable comments identified during curation. The automated preparation step repairs encoding where possible, removes blank text, and separates missing or invalid labels. Comments from the same video are kept in the same train/test partition.

## Dataset fields

The processed dataset contains `comment_id`, `video_id`, `category`, `text`, and `label`. The text and label are used for classification; video IDs are used to group the split.

## Annotation limitations

Slang is context-dependent and changes over time. The repository does not document formal inter-annotator agreement scores, individual annotator assignments, or a complete decision protocol for quotations, sarcasm, and other edge cases. Emoji-only labels depended on annotator judgment. Group discussion helped resolve ambiguous examples, but does not establish independently measured labeling reliability. These limitations should be considered when interpreting model errors and generalizing the findings.
