# Z3 pre-check (52 specs x 10 seeds, cpu (arm64, arm))

| bucket | specs | Z3 agrees with bucket | median solve (ms) | max solve (ms) | core size | core minimal |
|---|---|---|---|---|---|---|
| easy | 20 | 200/200 | 10.5 | 31.9 | - | - |
| hard | 20 | 200/200 | 47.3 | 184.3 | - | - |
| unsat | 12 | 120/120 | 0.7 | 8.7 | 3, 4, 5, 6, 8, 9 | 12/12 specs |


Unsat cores:

- unsat_000_cycle: canvas__plant, canvas__sofa, canvas__table, canvas__tv, right_of__plant__sofa, right_of__sofa__tv, right_of__table__plant, right_of__tv__table
- unsat_003_size_overflow: canvas__cup, canvas__plate, min_size__cup, min_size__plate, non_overlapping__cup__plate
- unsat_004_chain_overflow: above__apple__vase, below__apple__plate, below__plate__bottle, canvas__bottle, canvas__vase, min_size__apple, min_size__bottle, min_size__plate, min_size__vase
- unsat_007_mutual: above__vase__bottle, below__vase__bottle, canvas__bottle, canvas__vase
- unsat_008_inside_nonoverlap: canvas__banana, inside__banana__bowl, non_overlapping__banana__bowl
- unsat_011_inside_too_small: inside__lamp__chair, max_size__chair, min_size__lamp
- unsat_001_mutual: canvas__chair, canvas__lamp, left_of__chair__lamp, right_of__chair__lamp
- unsat_002_inside_nonoverlap: canvas__banana, inside__banana__bowl, non_overlapping__banana__bowl
- unsat_005_inside_too_small: inside__dog__cat, max_size__cat, min_size__dog
- unsat_006_cycle: canvas__backpack, canvas__bed, canvas__chair, left_of__backpack__chair, right_of__backpack__bed, right_of__bed__chair
- unsat_009_size_overflow: canvas__chair, canvas__table, min_size__chair, min_size__table, non_overlapping__table__chair
- unsat_010_chain_overflow: canvas__bench, canvas__dog, left_of__bench__cat, left_of__cat__bicycle, min_size__bench, min_size__bicycle, min_size__cat, min_size__dog, right_of__dog__bicycle
