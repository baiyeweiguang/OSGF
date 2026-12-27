# 构建与数据格式

## macOS 和 Apple Clang

以下示例假设 Eigen 与 Ceres 已在 `$DEPS` 下安装，`$OMP` 下有 `include/omp.h` 和 `lib/libomp.dylib`。将两个前缀指向实际目录。关闭 Ceres 对照时可省略 Ceres。Linux 上使用支持 OpenMP 的 GCC 或 Clang 时，通常由 CMake 自动定位 OpenMP。

```sh
DEPS="$PWD/.local/ba"
OMP="$PWD/.local"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DOSGF_CERES=ON \
  -DCMAKE_PREFIX_PATH="$DEPS" -DPython3_EXECUTABLE="$PWD/.venv/bin/python" \
  -DOpenMP_CXX_FLAGS="-Xpreprocessor -fopenmp -I$OMP/include" \
  -DOpenMP_CXX_LIB_NAMES=omp -DOpenMP_omp_LIBRARY="$OMP/lib/libomp.dylib"
cmake --build build -j 2
ctest --test-dir build -j 1 --output-on-failure
```

如果构建目录不是 `build`，运行 Python 脚本前设置 `OSGF_BUILD_DIR` 为绝对路径。默认启用 `-march=native`。跨处理器部署可设置 `-DOSGF_NATIVE=OFF`。

## 输入与结果

以小端机器为目标。所有数组按行连续存储，无对齐填充。整数为 32 位，浮点数为双精度。下文 N、M、Q 依次表示相机、点、观测的数量。相机及三维点的索引从零开始。

### 单目

常规入口为 BAL 文本 `graph.txt`。执行 `python tools/prepare_bal.py path/to/graph.txt` 生成同目录的 `graph.bin` 和 `graph.json`。`bench/run.py` 在首次读取时也会做这一步。保留原始相机顺序，以观测最多的相机为根，对共视图生成树。需要连通图，每个点至少两个不同相机观测。

1. 头部为 N、M、Q 三个整数。
2. 相机为 N × 9，依次是轴角旋转向量、平移、焦距、两个径向畸变系数。点为 M × 3 世界坐标。
3. 观测按三维点分组。依次为 M+1 个整数偏移量、Q 个整数相机编号、Q × 2 个像素坐标。
4. 最后是 N 个整数的树遍历顺序和 N 个整数的父节点编号，根的父节点为 -1。

投影沿用 BAL 约定。相机坐标 `v = R X + t`，像平面 `u = -v.xy / v.z`，像素预测为 `f (1 + k1 r² + k2 r⁴) u`。保留原始 BAL 问题的负深度观测。

### 标定双目

执行 `python solve.py stereo path/to/graph.bin --threads 2 --out estimate.bin`。双目输入使用正深度、水平基线和固定内参。参见[建图程序](../frontend/stereo_graph.py)。

1. 头部为 N、M、Q 三个整数，随后为浮点数基线 B。
2. 每帧 12 个浮点数，依次为 3 × 3 世界到相机旋转矩阵 R 和世界坐标系中的左相机中心 C。
3. 每条轨迹两个整数，分别为起始帧和长度。每个点的观测必须在连续帧内按时间顺序排列，每个相邻帧对至少有足够的共同三维点。
4. M × 3 个点坐标后接 Q × 3 个归一化观测，按轨迹分组。对 `v = R (X - C)`，预测为 `(v.x, v.y, v.x - B) / v.z`。

### 解文件

`--out` 指定的文件使用 [OSGBA01](../src/solution.hpp) 格式。36 字节头可用 Python 的 `struct.unpack("<8sIIIdd", header)` 读取，字段为以零结尾的标识、类型（1 双目，2 BAL）、N、M、基线和 SSE。随后每个相机 15 个浮点数，依次为 R、C、焦距和两项径向畸变。双目的最后三项为 1、0、0。末尾是 M × 3 个点坐标。基准程序中 Ceres 的内部导出格式不同，读取实现见[独立检查器](../bench/verify.py)。
