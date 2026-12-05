# ArrayCal Lab v1.3 · 八通道阵列校准与测角

用三个已知角度的导频估计八通道线阵的相对复增益和阵元位置，再对未见角度的 I/Q 测角。提供 MUSIC、MVDR 和 Bartlett，比较不校准、单角度校准和三角度校准。

[实验报告](evidence/report.html) · [设计与结果](docs/DESIGN.md) · [985 本科毕设灵感与原创边界](docs/INSPIRATION.md) · [真实 I/Q 导入](docs/SDR_CAPTURE.md)

[![ArrayCal 验证报告预览](evidence/preview.webp)](evidence/report.html)

## 验证结果

- **测角：**留出组包含 48 个合成阵列、2,304 次录波。单径、单源、参考通道名义 SNR 4 dB 时，MUSIC 角度 RMSE 为未校准 **8.93°**、单角度校准 **2.94°**、三角度校准 **0.17°**；加入相干反射后，三角度校准为 **2.60°**。
- **导入质控：**支持同步多通道 CF32。v1.3 的分块相位检查能拦截合成样本中被早期平均检查漏掉的单通道 −22° 到 +22° 跳变；所有通道同时出现相同相位跳变的对照仍通过。

上述结果均来自合成 IQ，未做实物阵列标定或外场测量。

## 复现

需要 Python 3.10+ 与 NumPy。

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m arraycal.lab analyze evidence/example.npz
python -m arraycal.lab bench build/holdout --split holdout
```

[角度与信噪比消融](docs/CALIBRATION_LAB.md)提供额外实验。合成时序夹具可用 `python -m arraycal.phase_fixture build/temporal` 生成。
