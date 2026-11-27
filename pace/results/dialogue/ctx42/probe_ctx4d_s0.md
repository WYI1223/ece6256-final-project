## Dev probe (probe 2, plain runs, spoke_words; paired bootstrap 10,000, seed 42)

| system | kind | pairs | should answer spoke | should not spoke | difference [95%] |
|---|---|---|---|---|---|
| ctx3f_s0 | 追问 (own) | 39 | 69% | 59% | +10.3 [-10.3, +30.8] |
| ctx3f_s0 | 事先说明 (note) | 27 | 33% | 37% | -3.7 [-22.2, +14.8] |
| ctx3f_s0 | 交接 (handoff) | 35 | 51% | 34% | +17.1 [+0.0, +34.3] |
| ctx3f_s0 | 全部 | 101 | 53% | 45% | +8.9 [-3.0, +20.8] |
| ctx4d_s0 | 追问 (own) | 39 | 28% | 15% | +12.8 [-5.1, +30.8] |
| ctx4d_s0 | 事先说明 (note) | 27 | 30% | 33% | -3.7 [-29.6, +22.2] |
| ctx4d_s0 | 交接 (handoff) | 35 | 34% | 6% | +28.6 [+8.6, +48.6] |
| ctx4d_s0 | 全部 | 101 | 31% | 17% | +13.9 [+2.0, +25.7] |

## 42b.3 G2 (point >= +28, lower bound > +10, announced point >= +15; written before any 42b number)

- ctx3f_s0: all +8.9 [-3.0, +20.8], announced -3.7 [-22.2, +14.8] -> G2 **not passed**
- ctx4d_s0: all +13.9 [+2.0, +25.7], announced -3.7 [-29.6, +22.2] -> G2 **not passed**

**ctx4d_s0 减 ctx3f_s0**（101 对，差值之差）：+5.0 [-11.9, +21.8]；ctx4d_s0 全部 +13.9 [+2.0, +25.7]，事先说明类 -3.7 [-29.6, +22.2]。按 42.3 第 1 条：**这个起点停：在测试流程里拿自己的上文做偏好训练，也没有让它动起来**。

