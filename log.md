sample script to test z3 solver on: 

```
 from dsl import ImageSpec, ObjectSpec, SpatialConstraint
 from solver import solve
 from visualize import render_layout
 
 spec = ImageSpec(
     objects=[
         ObjectSpec(id="apple", label="red apple", color="red", min_size=0.12),
         ObjectSpec(id="bowl", label="bowl", color="blue", min_size=0.32),
     ],
     constraints=[
         SpatialConstraint(relation="non_overlapping", subject="apple", target="bowl"),
         SpatialConstraint(relation="inside", subject="apple", target="bowl"),
     ],
     open_prompt="soft morning light",
 )
 result = solve(spec, seed=1)
 print(result.sat, result.solve_time_ms)
 for box in result.boxes.values():
     print(box.id, box.x1, box.y1, box.x2, box.y2)
 
 render_layout(result.boxes, "layout.png", title="apple in bowl")
```

should return False due to conflicting constraints and not display a successful layout.