# Verifier audit

Look at the image, not the verifier. In `labels.jsonl`, set `human` to `true`
when the property holds and `false` when it does not. Leave it `null` to skip.
Color is not in this sheet. The verifier never sees the Z3 boxes here either:
you are judging the image against the words of the check.

Raw images, when a run was saved with `--save-images`, are named
`images/{spec}_{style}_seed{seed}_{method}.png`. The panel PNGs have
boxes drawn on them; use the raw file when you have it.

## hard_000_count_chain__z3_layout__natural__0

Prompt: a photo of a black plate, three bottles, on a wooden table

| check | verifier | your label |
|---|---|---|
| `below__bottle_2__bottle_1` | pass | yes |
| `below__plate__bottle_1` | fail | no |
| `exact_count__bottle` | pass | yes |
| `presence__bottle_1` | pass | yes |
| `presence__bottle_2` | pass | yes |
| `presence__bottle_3` | pass | yes |
| `presence__plate` | fail | no |
| `right_of__bottle_2__bottle_1` | pass | yes |
| `right_of__bottle_3__bottle_2` | pass | yes |
| `right_of__bottle_3__plate` | fail | no |

## hard_000_count_chain__random_layout__natural__0

Prompt: a photo of a black plate, three bottles, on a wooden table

| check | verifier | your label |
|---|---|---|
| `below__bottle_2__bottle_1` | pass | yes |
| `below__plate__bottle_1` | fail | no |
| `exact_count__bottle` | fail | no |
| `presence__bottle_1` | pass | yes |
| `presence__bottle_2` | pass | yes |
| `presence__bottle_3` | fail | no |
| `presence__plate` | pass | yes |
| `right_of__bottle_2__bottle_1` | pass | yes |
| `right_of__bottle_3__bottle_2` | fail | no |
| `right_of__bottle_3__plate` | fail | no |

## hard_001_multi_object__z3_layout__natural__0

Prompt: a photo of a sofa, a plant, a tv, a red clock, in a living room

| check | verifier | your label |
|---|---|---|
| `above__plant__sofa` | pass | yes |
| `left_of__clock__tv` | pass | yes |
| `left_of__tv__plant` | pass | yes |
| `left_of__tv__sofa` | pass | yes |
| `non_overlapping__plant__clock` | pass | yes |
| `non_overlapping__sofa__clock` | pass | yes |
| `presence__clock` | pass | yes |
| `presence__plant` | pass | yes |
| `presence__sofa` | pass | yes |
| `presence__tv` | pass | yes |

## hard_001_multi_object__random_layout__natural__0

Prompt: a photo of a sofa, a plant, a tv, a red clock, in a living room

| check | verifier | your label |
|---|---|---|
| `above__plant__sofa` | fail | no |
| `left_of__clock__tv` | fail | no |
| `left_of__tv__plant` | fail | no |
| `left_of__tv__sofa` | fail | no |
| `non_overlapping__plant__clock` | fail | yes |
| `non_overlapping__sofa__clock` | fail | yes |
| `presence__clock` | fail | no |
| `presence__plant` | pass | yes |
| `presence__sofa` | pass | no |
| `presence__tv` | pass | yes |

## hard_002_containment__z3_layout__natural__0

Prompt: a photo of a pink apple, a black bowl, a banana, a plate, a book, on a wooden table

| check | verifier | your label |
|---|---|---|
| `inside__apple__bowl` | fail | no |
| `left_of__plate__book` | fail | no |
| `presence__apple` | pass | yes |
| `presence__banana` | pass | yes |
| `presence__book` | pass | yes |
| `presence__bowl` | pass | yes |
| `presence__plate` | fail | no |
| `right_of__bowl__banana` | fail | no |

## hard_002_containment__random_layout__natural__0

Prompt: a photo of a pink apple, a black bowl, a banana, a plate, a book, on a wooden table

| check | verifier | your label |
|---|---|---|
| `inside__apple__bowl` | fail | no |
| `left_of__plate__book` | fail | no |
| `presence__apple` | pass | yes |
| `presence__banana` | fail | no |
| `presence__book` | pass | yes |
| `presence__bowl` | fail | yes |
| `presence__plate` | fail | no |
| `right_of__bowl__banana` | fail | no |

## hard_003_colored_scene__z3_layout__natural__0

Prompt: a photo of a brown banana, a purple orange, a red bowl, on a wooden table, soft morning light

| check | verifier | your label |
|---|---|---|
| `above__banana__orange` | pass | no |
| `below__bowl__banana` | pass | yes |
| `left_of__banana__bowl` | pass | yes |
| `presence__banana` | pass | yes |
| `presence__bowl` | pass | yes |
| `presence__orange` | pass | no |
| `right_of__bowl__orange` | pass | no |

## hard_003_colored_scene__random_layout__natural__0

Prompt: a photo of a brown banana, a purple orange, a red bowl, on a wooden table, soft morning light

| check | verifier | your label |
|---|---|---|
| `above__banana__orange` | fail | no |
| `below__bowl__banana` | pass | yes |
| `left_of__banana__bowl` | pass | yes |
| `presence__banana` | pass | yes |
| `presence__bowl` | pass | yes |
| `presence__orange` | fail | no |
| `right_of__bowl__orange` | fail | no |

## hard_004_sized_chain__z3_layout__natural__0

Prompt: a photo of a white bed, an orange backpack, a clock, in a bedroom, soft morning light

| check | verifier | your label |
|---|---|---|
| `min_size__backpack` | pass | yes |
| `min_size__clock` | pass | yes |
| `presence__backpack` | pass | yes |
| `presence__bed` | pass | yes |
| `presence__clock` | pass | yes |
| `right_of__bed__backpack` | pass | yes |
| `right_of__clock__bed` | pass | yes |

## hard_004_sized_chain__random_layout__natural__0

Prompt: a photo of a white bed, an orange backpack, a clock, in a bedroom, soft morning light

| check | verifier | your label |
|---|---|---|
| `min_size__backpack` | pass | no |
| `min_size__clock` | pass | yes |
| `presence__backpack` | pass | no |
| `presence__bed` | pass | yes |
| `presence__clock` | pass | yes |
| `right_of__bed__backpack` | fail | no |
| `right_of__clock__bed` | pass | no |

## hard_005_count_chain__z3_layout__natural__0

Prompt: a photo of a brown book, three lamps, in a bedroom, a studio photo

| check | verifier | your label |
|---|---|---|
| `above__book__lamp_2` | fail | yes |
| `above__lamp_1__lamp_2` | pass | yes |
| `exact_count__lamp` | pass | yes |
| `left_of__lamp_1__lamp_2` | pass | yes |
| `presence__book` | fail | yes |
| `presence__lamp_1` | pass | yes |
| `presence__lamp_2` | pass | yes |
| `presence__lamp_3` | pass | yes |
| `right_of__lamp_3__lamp_1` | pass | yes |
| `right_of__lamp_3__lamp_2` | pass | yes |

## hard_005_count_chain__random_layout__natural__0

Prompt: a photo of a brown book, three lamps, in a bedroom, a studio photo

| check | verifier | your label |
|---|---|---|
| `above__book__lamp_2` | fail | no |
| `above__lamp_1__lamp_2` | fail | yes |
| `exact_count__lamp` | fail | no |
| `left_of__lamp_1__lamp_2` | fail | yes |
| `presence__book` | pass | no |
| `presence__lamp_1` | pass | yes |
| `presence__lamp_2` | fail | yes |
| `presence__lamp_3` | fail | no |
| `right_of__lamp_3__lamp_1` | fail | no |
| `right_of__lamp_3__lamp_2` | fail | no |

## hard_006_multi_object__z3_layout__natural__0

Prompt: a photo of a plant, a chair, a black bed, a lamp, a backpack, in a bedroom, overcast day

| check | verifier | your label |
|---|---|---|
| `below__backpack__chair` | pass | yes |
| `below__lamp__bed` | pass | yes |
| `left_of__lamp__backpack` | pass | yes |
| `left_of__lamp__chair` | pass | yes |
| `non_overlapping__plant__lamp` | pass | yes |
| `presence__backpack` | pass | yes |
| `presence__bed` | pass | yes |
| `presence__chair` | pass | yes |
| `presence__lamp` | pass | yes |
| `presence__plant` | pass | yes |
| `right_of__bed__backpack` | pass | yes |

## hard_006_multi_object__random_layout__natural__0

Prompt: a photo of a plant, a chair, a black bed, a lamp, a backpack, in a bedroom, overcast day

| check | verifier | your label |
|---|---|---|
| `below__backpack__chair` | pass | yes |
| `below__lamp__bed` | fail | no |
| `left_of__lamp__backpack` | fail | no |
| `left_of__lamp__chair` | fail | no |
| `non_overlapping__plant__lamp` | fail | no |
| `presence__backpack` | pass | yes |
| `presence__bed` | pass | no |
| `presence__chair` | pass | yes |
| `presence__lamp` | fail | no |
| `presence__plant` | pass | yes |
| `right_of__bed__backpack` | fail | no |

## hard_007_containment__z3_layout__natural__0

Prompt: a photo of a white apple, a purple bowl, a vase, a plate, a cup, on a wooden table, warm evening light

| check | verifier | your label |
|---|---|---|
| `above__cup__plate` | fail | no |
| `below__bowl__vase` | fail | yes |
| `inside__apple__bowl` | fail | no |
| `presence__apple` | pass | yes |
| `presence__bowl` | fail | yes |
| `presence__cup` | fail | no |
| `presence__plate` | fail | no |
| `presence__vase` | pass | yes |

## hard_007_containment__random_layout__natural__0

Prompt: a photo of a white apple, a purple bowl, a vase, a plate, a cup, on a wooden table, warm evening light

| check | verifier | your label |
|---|---|---|
| `above__cup__plate` | pass | yes |
| `below__bowl__vase` | fail | no |
| `inside__apple__bowl` | fail | no |
| `presence__apple` | pass | yes |
| `presence__bowl` | fail | no |
| `presence__cup` | pass | yes |
| `presence__plate` | pass | yes |
| `presence__vase` | fail | no |

## hard_008_colored_scene__z3_layout__natural__0

Prompt: a photo of a brown bed, a yellow clock, a purple book, a white backpack, in a bedroom

| check | verifier | your label |
|---|---|---|
| `above__book__backpack` | pass | no |
| `below__book__clock` | pass | no |
| `presence__backpack` | pass | yes |
| `presence__bed` | pass | yes |
| `presence__book` | pass | no |
| `presence__clock` | pass | yes |
| `right_of__backpack__bed` | pass | no |

## hard_008_colored_scene__random_layout__natural__0

Prompt: a photo of a brown bed, a yellow clock, a purple book, a white backpack, in a bedroom

| check | verifier | your label |
|---|---|---|
| `above__book__backpack` | fail | no |
| `below__book__clock` | fail | no |
| `presence__backpack` | fail | no |
| `presence__bed` | pass | yes |
| `presence__book` | fail | no |
| `presence__clock` | pass | yes |
| `right_of__backpack__bed` | fail | no |

## hard_009_sized_chain__z3_layout__natural__0

Prompt: a photo of an apple, a yellow banana, a plate, on a wooden table, warm evening light

| check | verifier | your label |
|---|---|---|
| `min_size__apple` | pass | yes |
| `min_size__plate` | pass | yes |
| `presence__apple` | pass | yes |
| `presence__banana` | pass | yes |
| `presence__plate` | pass | yes |
| `right_of__apple__plate` | pass | yes |
| `right_of__plate__banana` | pass | yes |

## hard_009_sized_chain__random_layout__natural__0

Prompt: a photo of an apple, a yellow banana, a plate, on a wooden table, warm evening light

| check | verifier | your label |
|---|---|---|
| `min_size__apple` | pass | yes |
| `min_size__plate` | pass | yes |
| `presence__apple` | pass | yes |
| `presence__banana` | pass | yes |
| `presence__plate` | pass | yes |
| `right_of__apple__plate` | fail | no |
| `right_of__plate__banana` | pass | no |

## hard_010_count_chain__z3_layout__natural__0

Prompt: a photo of a lamp, a chair, three red plants, in a bedroom, warm evening light

| check | verifier | your label |
|---|---|---|
| `above__chair__lamp` | pass | yes |
| `below__plant_3__plant_1` | pass | yes |
| `exact_count__plant` | pass | no |
| `left_of__plant_1__plant_2` | pass | yes |
| `left_of__plant_2__chair` | pass | yes |
| `left_of__plant_2__plant_3` | pass | yes |
| `presence__chair` | pass | yes |
| `presence__lamp` | pass | yes |
| `presence__plant_1` | pass | yes |
| `presence__plant_2` | pass | yes |
| `presence__plant_3` | pass | yes |

## hard_010_count_chain__random_layout__natural__0

Prompt: a photo of a lamp, a chair, three red plants, in a bedroom, warm evening light

| check | verifier | your label |
|---|---|---|
| `above__chair__lamp` | fail | no |
| `below__plant_3__plant_1` | fail | no |
| `exact_count__plant` | fail | no |
| `left_of__plant_1__plant_2` | fail | yes |
| `left_of__plant_2__chair` | fail | no |
| `left_of__plant_2__plant_3` | fail | no |
| `presence__chair` | pass | yes |
| `presence__lamp` | fail | no |
| `presence__plant_1` | pass | yes |
| `presence__plant_2` | fail | yes |
| `presence__plant_3` | fail | no |

## hard_011_multi_object__z3_layout__natural__0

Prompt: a photo of a dog, a black bench, a bird, an orange umbrella, a bicycle, in a park, warm evening light

| check | verifier | your label |
|---|---|---|
| `above__dog__bird` | fail | no |
| `below__umbrella__bicycle` | fail | no |
| `left_of__dog__bench` | fail | no |
| `left_of__dog__bird` | fail | no |
| `left_of__umbrella__bird` | fail | no |
| `non_overlapping__bench__umbrella` | pass | yes |
| `non_overlapping__dog__umbrella` | fail | no |
| `presence__bench` | pass | yes |
| `presence__bicycle` | pass | yes |
| `presence__bird` | fail | no |
| `presence__dog` | fail | no |
| `presence__umbrella` | pass | yes |

## hard_011_multi_object__random_layout__natural__0

Prompt: a photo of a dog, a black bench, a bird, an orange umbrella, a bicycle, in a park, warm evening light

| check | verifier | your label |
|---|---|---|
| `above__dog__bird` | pass | yes |
| `below__umbrella__bicycle` | fail | no |
| `left_of__dog__bench` | fail | no |
| `left_of__dog__bird` | pass | yes |
| `left_of__umbrella__bird` | pass | yes |
| `non_overlapping__bench__umbrella` | fail | no |
| `non_overlapping__dog__umbrella` | fail | no |
| `presence__bench` | fail | no |
| `presence__bicycle` | pass | yes |
| `presence__bird` | pass | yes |
| `presence__dog` | pass | yes |
| `presence__umbrella` | pass | yes |

## hard_012_containment__z3_layout__natural__0

Prompt: a photo of a yellow orange, a white bowl, a plate, an apple, a cup, on a wooden table, soft morning light

| check | verifier | your label |
|---|---|---|
| `inside__orange__bowl` | fail |  |
| `presence__apple` | fail |  |
| `presence__bowl` | fail |  |
| `presence__cup` | pass |  |
| `presence__orange` | pass |  |
| `presence__plate` | fail |  |
| `right_of__plate__bowl` | fail |  |
| `right_of__plate__cup` | fail |  |

## hard_012_containment__random_layout__natural__0

Prompt: a photo of a yellow orange, a white bowl, a plate, an apple, a cup, on a wooden table, soft morning light

| check | verifier | your label |
|---|---|---|
| `inside__orange__bowl` | fail |  |
| `presence__apple` | fail |  |
| `presence__bowl` | fail |  |
| `presence__cup` | pass |  |
| `presence__orange` | fail |  |
| `presence__plate` | fail |  |
| `right_of__plate__bowl` | fail |  |
| `right_of__plate__cup` | fail |  |

## hard_013_colored_scene__z3_layout__natural__0

Prompt: a photo of a brown banana, a blue book, a green plate, on a wooden table, a studio photo

| check | verifier | your label |
|---|---|---|
| `below__banana__book` | fail |  |
| `below__banana__plate` | pass |  |
| `presence__banana` | pass |  |
| `presence__book` | fail |  |
| `presence__plate` | pass |  |
| `right_of__plate__banana` | pass |  |

## hard_013_colored_scene__random_layout__natural__0

Prompt: a photo of a brown banana, a blue book, a green plate, on a wooden table, a studio photo

| check | verifier | your label |
|---|---|---|
| `below__banana__book` | fail |  |
| `below__banana__plate` | fail |  |
| `presence__banana` | pass |  |
| `presence__book` | pass |  |
| `presence__plate` | pass |  |
| `right_of__plate__banana` | pass |  |

## hard_014_sized_chain__z3_layout__natural__0

Prompt: a photo of a brown sofa, a pink lamp, a plant, in a living room

| check | verifier | your label |
|---|---|---|
| `left_of__plant__sofa` | fail |  |
| `min_size__lamp` | pass |  |
| `min_size__plant` | fail |  |
| `presence__lamp` | pass |  |
| `presence__plant` | fail |  |
| `presence__sofa` | pass |  |
| `right_of__plant__lamp` | fail |  |

## hard_014_sized_chain__random_layout__natural__0

Prompt: a photo of a brown sofa, a pink lamp, a plant, in a living room

| check | verifier | your label |
|---|---|---|
| `left_of__plant__sofa` | fail |  |
| `min_size__lamp` | fail |  |
| `min_size__plant` | pass |  |
| `presence__lamp` | fail |  |
| `presence__plant` | pass |  |
| `presence__sofa` | pass |  |
| `right_of__plant__lamp` | fail |  |

## hard_015_count_chain__z3_layout__natural__0

Prompt: a photo of a bird, three dogs, in a park, warm evening light

| check | verifier | your label |
|---|---|---|
| `above__dog_2__dog_1` | pass |  |
| `above__dog_3__dog_1` | pass |  |
| `exact_count__dog` | pass |  |
| `left_of__dog_1__dog_2` | pass |  |
| `presence__bird` | fail |  |
| `presence__dog_1` | pass |  |
| `presence__dog_2` | pass |  |
| `presence__dog_3` | pass |  |
| `right_of__dog_2__bird` | fail |  |
| `right_of__dog_3__dog_2` | pass |  |

## hard_015_count_chain__random_layout__natural__0

Prompt: a photo of a bird, three dogs, in a park, warm evening light

| check | verifier | your label |
|---|---|---|
| `above__dog_2__dog_1` | pass |  |
| `above__dog_3__dog_1` | pass |  |
| `exact_count__dog` | pass |  |
| `left_of__dog_1__dog_2` | fail |  |
| `presence__bird` | fail |  |
| `presence__dog_1` | pass |  |
| `presence__dog_2` | pass |  |
| `presence__dog_3` | pass |  |
| `right_of__dog_2__bird` | fail |  |
| `right_of__dog_3__dog_2` | pass |  |

## hard_016_multi_object__z3_layout__natural__0

Prompt: a photo of a bird, a bicycle, a dog, a bench, an umbrella, in a park, a studio photo

| check | verifier | your label |
|---|---|---|
| `below__umbrella__bicycle` | fail |  |
| `left_of__bird__umbrella` | pass |  |
| `non_overlapping__bicycle__bench` | fail |  |
| `presence__bench` | pass |  |
| `presence__bicycle` | fail |  |
| `presence__bird` | pass |  |
| `presence__dog` | pass |  |
| `presence__umbrella` | pass |  |
| `right_of__bicycle__bird` | fail |  |
| `right_of__bird__bench` | pass |  |
| `right_of__dog__bench` | pass |  |
| `right_of__dog__bird` | pass |  |

## hard_016_multi_object__random_layout__natural__0

Prompt: a photo of a bird, a bicycle, a dog, a bench, an umbrella, in a park, a studio photo

| check | verifier | your label |
|---|---|---|
| `below__umbrella__bicycle` | pass |  |
| `left_of__bird__umbrella` | fail |  |
| `non_overlapping__bicycle__bench` | fail |  |
| `presence__bench` | pass |  |
| `presence__bicycle` | pass |  |
| `presence__bird` | fail |  |
| `presence__dog` | pass |  |
| `presence__umbrella` | pass |  |
| `right_of__bicycle__bird` | fail |  |
| `right_of__bird__bench` | fail |  |
| `right_of__dog__bench` | pass |  |
| `right_of__dog__bird` | fail |  |

## hard_017_containment__z3_layout__natural__0

Prompt: a photo of a black orange, a blue bowl, a cup, a banana, a book, on a wooden table

| check | verifier | your label |
|---|---|---|
| `above__banana__book` | pass |  |
| `inside__orange__bowl` | fail |  |
| `left_of__cup__bowl` | fail |  |
| `presence__banana` | pass |  |
| `presence__book` | pass |  |
| `presence__bowl` | fail |  |
| `presence__cup` | fail |  |
| `presence__orange` | fail |  |
| `right_of__book__cup` | fail |  |

## hard_017_containment__random_layout__natural__0

Prompt: a photo of a black orange, a blue bowl, a cup, a banana, a book, on a wooden table

| check | verifier | your label |
|---|---|---|
| `above__banana__book` | pass |  |
| `inside__orange__bowl` | fail |  |
| `left_of__cup__bowl` | fail |  |
| `presence__banana` | pass |  |
| `presence__book` | pass |  |
| `presence__bowl` | pass |  |
| `presence__cup` | fail |  |
| `presence__orange` | fail |  |
| `right_of__book__cup` | fail |  |

## hard_018_colored_scene__z3_layout__natural__0

Prompt: a photo of a green vase, a purple tv, a red plant, a yellow sofa, in a living room, overcast day

| check | verifier | your label |
|---|---|---|
| `above__sofa__vase` | pass |  |
| `left_of__sofa__plant` | pass |  |
| `presence__plant` | pass |  |
| `presence__sofa` | pass |  |
| `presence__tv` | pass |  |
| `presence__vase` | pass |  |
| `right_of__tv__sofa` | pass |  |

## hard_018_colored_scene__random_layout__natural__0

Prompt: a photo of a green vase, a purple tv, a red plant, a yellow sofa, in a living room, overcast day

| check | verifier | your label |
|---|---|---|
| `above__sofa__vase` | fail |  |
| `left_of__sofa__plant` | fail |  |
| `presence__plant` | pass |  |
| `presence__sofa` | pass |  |
| `presence__tv` | pass |  |
| `presence__vase` | pass |  |
| `right_of__tv__sofa` | fail |  |

## hard_019_sized_chain__z3_layout__natural__0

Prompt: a photo of a black bench, a bicycle, an umbrella, in a park

| check | verifier | your label |
|---|---|---|
| `left_of__bench__bicycle` | pass |  |
| `left_of__umbrella__bench` | pass |  |
| `min_size__bicycle` | pass |  |
| `min_size__umbrella` | pass |  |
| `presence__bench` | pass |  |
| `presence__bicycle` | pass |  |
| `presence__umbrella` | pass |  |

## hard_019_sized_chain__random_layout__natural__0

Prompt: a photo of a black bench, a bicycle, an umbrella, in a park

| check | verifier | your label |
|---|---|---|
| `left_of__bench__bicycle` | fail |  |
| `left_of__umbrella__bench` | fail |  |
| `min_size__bicycle` | fail |  |
| `min_size__umbrella` | pass |  |
| `presence__bench` | pass |  |
| `presence__bicycle` | fail |  |
| `presence__umbrella` | pass |  |
