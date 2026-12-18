# Verifier audit

Look at the image, not the verifier. In `labels.jsonl`, set `human` to `true`
when the property holds and `false` when it does not. Leave it `null` to skip.
Color is not in this sheet. The verifier never sees the Z3 boxes here either:
you are judging the image against the words of the check.

Raw images, when a run was saved with `--save-images`, are named
`images/{spec}_{style}_seed{seed}_{method}.png`. The panel PNGs have
boxes drawn on them; use the raw file when you have it.

## easy_003_pair_count__z3_layout__natural__0

Prompt: a photo of two chairs, in a bedroom, warm evening light

| check | verifier | your label |
|---|---|---|
| `presence__chair_2` | pass | yes |

## easy_003_pair_count__random_layout__natural__0

Prompt: a photo of two chairs, in a bedroom, warm evening light

| check | verifier | your label |
|---|---|---|
| `presence__chair_2` | pass | yes |

## easy_003_pair_count__plain_gligen__natural__0

Prompt: a photo of two chairs, in a bedroom, warm evening light

| check | verifier | your label |
|---|---|---|
| `presence__chair_2` | fail | no |

## easy_003_pair_count__z3_layout__objects__0

Prompt: in a bedroom, warm evening light, with chair, chair

| check | verifier | your label |
|---|---|---|
| `presence__chair_2` | fail | yes |

## easy_003_pair_count__random_layout__objects__0

Prompt: in a bedroom, warm evening light, with chair, chair

| check | verifier | your label |
|---|---|---|
| `presence__chair_2` | pass | yes |

## easy_003_pair_count__plain_gligen__objects__0

Prompt: in a bedroom, warm evening light, with chair, chair

| check | verifier | your label |
|---|---|---|
| `presence__chair_2` | fail | no |

## easy_003_pair_count__z3_layout__natural__1

Prompt: a photo of two chairs, in a bedroom, warm evening light

| check | verifier | your label |
|---|---|---|
| `presence__chair_2` | fail | no |

## easy_003_pair_count__random_layout__natural__1

Prompt: a photo of two chairs, in a bedroom, warm evening light

| check | verifier | your label |
|---|---|---|
| `presence__chair_2` | fail | no |

## easy_003_pair_count__plain_gligen__natural__1

Prompt: a photo of two chairs, in a bedroom, warm evening light

| check | verifier | your label |
|---|---|---|
| `presence__chair_2` | fail | no |

## easy_003_pair_count__z3_layout__objects__1

Prompt: in a bedroom, warm evening light, with chair, chair

| check | verifier | your label |
|---|---|---|
| `presence__chair_2` | fail | no |

## easy_003_pair_count__random_layout__objects__1

Prompt: in a bedroom, warm evening light, with chair, chair

| check | verifier | your label |
|---|---|---|
| `presence__chair_2` | pass | yes |

## easy_003_pair_count__plain_gligen__objects__1

Prompt: in a bedroom, warm evening light, with chair, chair

| check | verifier | your label |
|---|---|---|
| `presence__chair_2` | fail | no |

## easy_003_pair_count__z3_layout__natural__2

Prompt: a photo of two chairs, in a bedroom, warm evening light

| check | verifier | your label |
|---|---|---|
| `presence__chair_2` | pass | yes |

## easy_003_pair_count__random_layout__natural__2

Prompt: a photo of two chairs, in a bedroom, warm evening light

| check | verifier | your label |
|---|---|---|
| `presence__chair_2` | pass | yes |

## easy_003_pair_count__plain_gligen__natural__2

Prompt: a photo of two chairs, in a bedroom, warm evening light

| check | verifier | your label |
|---|---|---|
| `presence__chair_2` | pass | yes |

## easy_003_pair_count__z3_layout__objects__2

Prompt: in a bedroom, warm evening light, with chair, chair

| check | verifier | your label |
|---|---|---|
| `presence__chair_2` | fail | no |

## easy_003_pair_count__random_layout__objects__2

Prompt: in a bedroom, warm evening light, with chair, chair

| check | verifier | your label |
|---|---|---|
| `presence__chair_2` | pass | yes |

## easy_003_pair_count__plain_gligen__objects__2

Prompt: in a bedroom, warm evening light, with chair, chair

| check | verifier | your label |
|---|---|---|
| `presence__chair_2` | fail | no |

## easy_000_single_color__z3_layout__natural__0

Prompt: a photo of a brown chair, in a living room, soft morning light

| check | verifier | your label |
|---|---|---|
| `presence__chair` | pass | yes |

## easy_001_pair_relation__z3_layout__natural__0

Prompt: a photo of a backpack, a bed, in a bedroom, warm evening light

| check | verifier | your label |
|---|---|---|
| `presence__bed` | pass | yes |

## easy_006_pair_colored__z3_layout__natural__0

Prompt: a photo of a purple orange, a green bowl, on a wooden table, soft morning light

| check | verifier | your label |
|---|---|---|
| `presence__orange` | pass | yes |

## easy_009_pair_relation__z3_layout__natural__0

Prompt: a photo of a book, a plant, in a bedroom

| check | verifier | your label |
|---|---|---|
| `presence__plant` | pass | no |

## hard_001_multi_object__z3_layout__natural__0

Prompt: a photo of a sofa, a plant, a tv, a red clock, in a living room

| check | verifier | your label |
|---|---|---|
| `presence__tv` | pass | yes |

## hard_002_containment__z3_layout__natural__0

Prompt: a photo of a pink apple, a black bowl, a banana, a plate, a book, on a wooden table

| check | verifier | your label |
|---|---|---|
| `right_of__bowl__banana` | fail | no |

## easy_000_single_color__random_layout__natural__0

Prompt: a photo of a brown chair, in a living room, soft morning light

| check | verifier | your label |
|---|---|---|
| `presence__chair` | pass | yes |

## easy_001_pair_relation__random_layout__natural__0

Prompt: a photo of a backpack, a bed, in a bedroom, warm evening light

| check | verifier | your label |
|---|---|---|
| `presence__bed` | pass | yes |

## easy_006_pair_colored__random_layout__natural__0

Prompt: a photo of a purple orange, a green bowl, on a wooden table, soft morning light

| check | verifier | your label |
|---|---|---|
| `presence__orange` | pass | yes |

## easy_009_pair_relation__random_layout__natural__0

Prompt: a photo of a book, a plant, in a bedroom

| check | verifier | your label |
|---|---|---|
| `presence__plant` | pass | yes |

## hard_001_multi_object__random_layout__natural__0

Prompt: a photo of a sofa, a plant, a tv, a red clock, in a living room

| check | verifier | your label |
|---|---|---|
| `presence__tv` | pass | yes |

## hard_002_containment__random_layout__natural__0

Prompt: a photo of a pink apple, a black bowl, a banana, a plate, a book, on a wooden table

| check | verifier | your label |
|---|---|---|
| `right_of__bowl__banana` | fail | no |

## easy_000_single_color__plain_gligen__natural__0

Prompt: a photo of a brown chair, in a living room, soft morning light

| check | verifier | your label |
|---|---|---|
| `presence__chair` | pass | yes |

## easy_001_pair_relation__plain_gligen__natural__0

Prompt: a photo of a backpack, a bed, in a bedroom, warm evening light

| check | verifier | your label |
|---|---|---|
| `presence__bed` | pass | yes |

## easy_006_pair_colored__plain_gligen__natural__0

Prompt: a photo of a purple orange, a green bowl, on a wooden table, soft morning light

| check | verifier | your label |
|---|---|---|
| `presence__orange` | fail | no |

## easy_009_pair_relation__plain_gligen__natural__0

Prompt: a photo of a book, a plant, in a bedroom

| check | verifier | your label |
|---|---|---|
| `presence__plant` | pass | yes |

## hard_001_multi_object__plain_gligen__natural__0

Prompt: a photo of a sofa, a plant, a tv, a red clock, in a living room

| check | verifier | your label |
|---|---|---|
| `presence__tv` | pass | yes |

## hard_002_containment__plain_gligen__natural__0

Prompt: a photo of a pink apple, a black bowl, a banana, a plate, a book, on a wooden table

| check | verifier | your label |
|---|---|---|
| `right_of__bowl__banana` | fail | no |

## easy_000_single_color__z3_layout__objects__0

Prompt: in a living room, soft morning light, with brown chair

| check | verifier | your label |
|---|---|---|
| `presence__chair` | pass | yes |

## easy_001_pair_relation__z3_layout__objects__0

Prompt: in a bedroom, warm evening light, with backpack, bed

| check | verifier | your label |
|---|---|---|
| `presence__bed` | pass | yes |

## easy_006_pair_colored__z3_layout__objects__0

Prompt: on a wooden table, soft morning light, with purple orange, green bowl

| check | verifier | your label |
|---|---|---|
| `presence__orange` | pass | yes |

## easy_009_pair_relation__z3_layout__objects__0

Prompt: in a bedroom, with book, plant

| check | verifier | your label |
|---|---|---|
| `presence__plant` | pass | yes |

## hard_001_multi_object__z3_layout__objects__0

Prompt: in a living room, with sofa, plant, tv, red clock

| check | verifier | your label |
|---|---|---|
| `presence__tv` | pass | yes |

## hard_002_containment__z3_layout__objects__0

Prompt: on a wooden table, with pink apple, black bowl, banana, plate, book

| check | verifier | your label |
|---|---|---|
| `right_of__bowl__banana` | fail | no |

## easy_000_single_color__random_layout__objects__0

Prompt: in a living room, soft morning light, with brown chair

| check | verifier | your label |
|---|---|---|
| `presence__chair` | pass | yes |

## easy_001_pair_relation__random_layout__objects__0

Prompt: in a bedroom, warm evening light, with backpack, bed

| check | verifier | your label |
|---|---|---|
| `presence__bed` | pass | yes |

## easy_006_pair_colored__random_layout__objects__0

Prompt: on a wooden table, soft morning light, with purple orange, green bowl

| check | verifier | your label |
|---|---|---|
| `presence__orange` | pass | yes |

## easy_009_pair_relation__random_layout__objects__0

Prompt: in a bedroom, with book, plant

| check | verifier | your label |
|---|---|---|
| `presence__plant` | pass | yes |

## hard_001_multi_object__random_layout__objects__0

Prompt: in a living room, with sofa, plant, tv, red clock

| check | verifier | your label |
|---|---|---|
| `presence__tv` | pass | yes |

## hard_002_containment__random_layout__objects__0

Prompt: on a wooden table, with pink apple, black bowl, banana, plate, book

| check | verifier | your label |
|---|---|---|
| `right_of__bowl__banana` | fail | no |

## easy_000_single_color__plain_gligen__objects__0

Prompt: in a living room, soft morning light, with brown chair

| check | verifier | your label |
|---|---|---|
| `presence__chair` | pass | yes |

## easy_001_pair_relation__plain_gligen__objects__0

Prompt: in a bedroom, warm evening light, with backpack, bed

| check | verifier | your label |
|---|---|---|
| `presence__bed` | pass | yes |
