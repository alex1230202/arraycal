# ArrayCal Lab v1.3 · 八通道阵列校准与测角

一个通信算法验证项目：用已知角度的导频修正八通道线阵的复增益与阵元位置，再对未见角度的合成 IQ 做测角。对照未校准、仅单角度复增益校准、三角度联合校准和仿真真值。

[离线报告](evidence/report.html) · [985 本科毕设调研与原创边界](docs/INSPIRATION.md) · [设计、结果与简历](docs/DESIGN.md) · [校准角度练习与消融](docs/CALIBRATION_LAB.md)

[![ArrayCal 验证报告预览](evidence/preview.webp)](evidence/report.html)

## 快速复现

Python 3.10+，依赖 NumPy。用浏览器打开报告不需要 Python，也不需要联网。

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m arraycal.lab analyze evidence/example.npz
python -m arraycal.lab bench build/holdout --split holdout
python -m arraycal.sensitivity build/angles
python docs/render.py build/holdout/summary.json build/holdout/report.html build/angles/angle-summary.json
```

Windows 也可使用这些命令；如 Python 命令叫 `py`，将 `python` 替换成 `py`。自带样例是单径、4 dB、带 -58°/0°/+58° 的已知校准导频。默认 MUSIC，亦可用 `--algorithm mvdr` 或 `bartlett`。

## 结果摘要

独立留出组含 48 个合成阵列，2,304 次录波实例（含单径、相干反射），每种模式使用配对输入。在单径、给定一个源、参考通道名义 SNR 为 4 dB 时，MUSIC 角度 RMSE 为：未校准 **8.93°**、单角度复增益校准 **2.94°**、三角度联合校准 **0.17°**。同一 SNR 放入相干反射后，联合校准 RMSE 为 **2.60°**，不声称解决了多径分离。

项目完全使用自生成的复数基带数据，未进行实物阵列标定或外场测量。

## 同步 SDR 数据导入

[采样与验收手册](docs/SDR_CAPTURE.md)：支持 CF32 同步多通道 IQ、导频一致性与独立探针；合成文件验证通过，未连接实物设备。

**v1.3** 增加已知导频分块相位稳定性检查；检测单通道相位跳变与渐变，并阻止不可靠的校准输出。


**时序质控对照（合成 IQ）：**曾有单通道相位在同一导频内从 −22° 跳到 +22°，整体平均后仍骗过独立探针。v1.3 按时间分块检测相对参考通道的相位漂移，该例输出质量错误码 3 并抑制校准角度。同步公共相位变化的对照仍通过。

仓库保留概要、示例录波与验收输出。大体积试验 CSV 可用上面的 `bench`、`sensitivity` 两个命令生成；原始时序质控夹具可用 `python -m arraycal.phase_fixture build/temporal` 生成。两种来源均为合成，未声称真机标定。
