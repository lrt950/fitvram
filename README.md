# fitvram

Run GGUF large language models on **native Windows x86_64** with a consumer NVIDIA GPU. When the weights do not fit in VRAM, fitvram decides how many layers stay on the GPU and leaves the rest memory-mapped, so Windows can keep them in system RAM or page them from the SSD.

fitvram is not an inference engine and it does not ship model weights. It reads the GPU and RAM, writes an offload plan, and starts an official [llama.cpp](https://github.com/ggml-org/llama.cpp) Windows CUDA build (`llama-cli` or `llama-server`).

在消费级 NVIDIA 显卡（大约 6–12 GB 显存，其他容量也可以）上，用原生 Windows x86_64 运行大于显存的 GGUF 模型。装不进显存的权重留在系统内存里；内存也不够时，通过内存映射从固态硬盘按页读取。WSL 可以另外使用，但不是本工具的安装路径。

## 这个项目做什么

fitvram 做四件事：

1. 用 `nvidia-smi` 读取显卡名称、总显存、空闲显存和驱动版本，并读取系统内存。
2. 扫描本地 GGUF 的文件头（不把权重读进内存），按张量统计每一层有多大，并估算 KV cache。
3. 给出卸载方案：多少层进显存、其余权重预计留在内存还是从固态分页、llama.cpp 的 `-ngl` 和 `--load-mode`。
4. 用官方 Windows CUDA 构建启动 `llama-cli.exe`（对话）或 `llama-server.exe`（本机 HTTP 服务）。

没有显卡时也可以只跑规划器。用 `--vram-mib` 和 `--ram-mib` 填入假设的容量即可，测试就是这样做的。

## 硬件与系统假设

- Windows 10 或 Windows 11，64 位，x86_64。脚本会拒绝 32 位系统。
- NVIDIA 显卡和 NVIDIA 官方驱动（Game Ready 或 Studio 均可）。装好后，在 PowerShell 里执行 `nvidia-smi` 应能看到表格。
- 内存越大，能常驻的 CPU 侧权重越多，越不容易落到固态上。16 GB 可以起步，32 GB 更从容。
- 模型文件放在本地固态硬盘（NTFS）。机械盘、网络盘、OneDrive 占位文件都会让内存映射卡死或慢到不可用。
- 不需要单独安装完整的 CUDA Toolkit。llama.cpp 的 Windows 压缩包里已经带了对应的 CUDA 运行库 DLL。

### 驱动和 CUDA

`nvidia-smi` 表格顶部的 `CUDA Version` 是**这块驱动最高能跑的 CUDA 版本**，不是你电脑里另外装过的 Toolkit。

| 驱动报告的 CUDA Version | `setup.ps1` 的默认行为 |
| --- | --- |
| 大于等于 13.5 | 下载 CUDA 13.5 的 Windows x64 包 |
| 大于等于 12.4 且小于 13.5 | 下载 CUDA 12.4 的包（更常见的消费级驱动） |
| 低于 12.4 | 停止并提示先更新驱动 |

当前脚本钉住的上游标签是 **b13007**。需要别的标签时：

```powershell
.\scripts\setup.ps1 -Tag b13007 -Cuda 12.4
```

`-Cuda Auto` 按上面的表选择。`-DryRun` 只打印将要下载的 URL，不下载。

笔记本双显卡：只要 `nvidia-smi` 能看到 NVIDIA 设备即可。如果空闲显存小得不正常，在 Windows 图形设置里把 `llama-cli.exe` 设为高性能。

## 安装

在 PowerShell 里：

```powershell
git clone https://github.com/lrt950/fitvram.git fitvram
cd fitvram
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup.ps1
```

也可以用 cmd：

```bat
scripts\setup.cmd
```

`setup.ps1` 会：

- 确认系统是 64 位 Windows，而不是 WSL。
- 运行 `nvidia-smi` 并读取 CUDA Version。
- 从 `https://github.com/ggml-org/llama.cpp/releases` 下载对应的 `llama-<tag>-bin-win-cuda-<版本>-x64.zip`，解压到 `runtime\`（该目录已在 `.gitignore` 里，不会被提交）。
- 检查 `py -3` 或 `python` 是否为 3.10 或更新。Python 请从 [python.org](https://www.python.org/downloads/windows/) 安装，并勾选 py launcher。Microsoft Store 的 python 占位程序不能用。

如果执行策略拦住脚本，用上面的 `-ExecutionPolicy Bypass`，或只对当前用户设置 `RemoteSigned`。

已经自己编译或下载了 llama.cpp 时，不必再跑下载，把路径交给启动脚本：

```powershell
.\scripts\launch.ps1 -Model D:\models\your-model.gguf -LlamaBin C:\llama\llama-cli.exe
```

## 准备模型

本仓库**不包含、也不下载**模型权重。请自行准备一个你有权使用的 GGUF 文件，例如从 Hugging Face 下载的量化权重，放到本地固态硬盘：

```text
D:\models\qwen2.5-14b-instruct-q4_k_m.gguf
```

Q4_K_M、Q5_K_M、Q6_K、Q8_0、IQ 量化都可以。规划器读的是文件里的张量类型和维度，不需要你先算字节数。

只支持**单个** GGUF。分片模型（多份 shard）不会被自动加总；只把其中一个文件交给规划器会低估体积。

`.gitignore` 已经忽略 `*.gguf`、`*.safetensors` 和 `runtime\`。不要把权重或 llama.cpp 的二进制提交进来。

## 显存、内存、固态怎么分

llama.cpp 不会把“放不进显存的权重”复制成另一份文件。默认的加载方式是把 GGUF **内存映射**进进程：

- 映射页由这个文件本身支撑。Windows 把正在用的页留在物理内存里，其余留在磁盘上。
- 这不是把整个模型写进页面文件。页面文件仍应保持开启；如果系统提示提交额度耗尽，再加大页面文件。
- `--load-mode none` 会把权重复制进普通内存，低内存机器更容易失败。fitvram 默认不选它。
- `--load-mode mmap+mlock` 试图把映射页锁在物理内存里。CPU 侧权重必须先放得进内存预算，否则 fitvram 会退回普通 `mmap`。Windows 的锁页还受工作集上限影响，llama.cpp 锁不住时会在自己的日志里说明，推理仍可能继续。

权重和 KV cache 不是一回事：

- **权重**在 GGUF 里，可以映射，所以超出内存的部分能从固态按页读取。
- **KV cache** 是运行时按上下文长度现算的，不在文件里，不能靠映射分页。放不进显存的 KV 必须放进内存。放不进内存时，fitvram 会自动减小 `--ctx`（可用 `--no-shrink-ctx` 禁止），或提示改用更小的 KV 类型。

层怎么进显存，按当前 llama.cpp 的规则估算（与钉住的 b13007 一致）：

- `-ngl N` 是设备槽位，不是“前 N 个重复层”。其中 **1 个槽位是输出层**，其余槽位是**最后面的重复层**。
- `-ngl all` 等于 `层数 + 1`：全部重复层和输出层都在显存里。
- **token embedding（输入层）始终留在 CPU**，即使 `-ngl all`。这部分通常不大，走内存映射。
- 专家张量（名字匹配 `ffn_up_exps`、`ffn_gate_exps`、`ffn_down_exps`、`ffn_gate_up_exps` 以及带 `chexps` 的同类）在 `--cpu-moe` 时全部留在 CPU。共享专家（`shexp`）仍跟着所在层走。稠密层能进显存、专家留在内存或固态，往往比“整层搬一半”更适合小显存上的 MoE。

显存预算默认是空闲显存的 90%，并且预留夹在 512–1536 MiB 之间、不超过空闲显存的一半。这块预留用来盖住 CUDA 上下文、计算缓冲和碎片，**不是** llama.cpp 计算图的实测值。内存预算在知道“可用内存”时至少留出 1 GiB 或可用内存的 8%；只知道总内存时留出 2 GiB 或总量的 20%。

方案里的 `tier`：

| tier | 含义 |
| --- | --- |
| `gpu` | 重复层和输出层都在显存里。token embedding 仍在内存。 |
| `vram+ram` | 只有一部分重复层在显存里，其余权重预计能常驻内存。 |
| `vram+ram+ssd` | CPU 侧权重大于内存预算。多出来的字节从 GGUF 所在磁盘按页读取。 |
| `ram` / `ram+ssd` | 没有层放进显存（例如显存预算为 0）。 |
| `unfittable` | 主要是 KV 在显存和内存里都放不下。 |
| `over-budget` | 你用 `--n-gpu-layers` 指定的值超出估算。默认不会启动。 |

稠密模型一旦进入 `vram+ram+ssd`，每个 token 都可能把那些层从磁盘读一遍，速度会掉到磁盘带宽。MoE 每个 token 只碰到少数专家，体感通常好于同等体积的稠密模型。把文件放在本地 SSD 上仍然是前提。

显存预算低于 10 GiB 时，启动参数会把 batch 降到 512/256 或 256/128，避免临时缓冲把显存撑破。需要更高吞吐时再自己加大 `--batch` 和 `--ubatch`。

和 llama.cpp 自带的 `--fit` 的差别：`--fit` 只按设备显存收缩未指定的参数，不会告诉你 CPU 侧权重会留在内存还是从固态分页，也不会在“整层进显存”和“专家留在 CPU”之间做选择。fitvram 默认传 `--fit off`，让 `-ngl` 和 `--load-mode` 保持方案里的值。若希望层数仍交给上游，加 `--upstream-fit`（命令变成 `-ngl auto --fit on`），加载模式仍由 fitvram 决定。

## 启动

真实模型：

```powershell
.\scripts\launch.ps1 -Model D:\models\qwen2.5-14b-instruct-q4_k_m.gguf -Context 4096
```

先看方案、不加载模型：

```powershell
.\scripts\launch.ps1 -Model D:\models\qwen2.5-14b-instruct-q4_k_m.gguf -DryRun
```

本机 HTTP 服务（只监听 127.0.0.1）：

```powershell
.\scripts\launch.ps1 -Model D:\models\your-model.gguf -Server -Port 8080
```

PowerShell 参数后面的 `--` 会原样传给 llama.cpp，例如温度：

```powershell
.\scripts\launch.ps1 -Model D:\models\your-model.gguf -- --temp 0.7
```

cmd 入口是 `scripts\launch.cmd`，参数相同。

不经过脚本时，在仓库根目录：

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:FITVRAM_ROOT = "$PWD"
py -3 -m fitvram run --model D:\models\your-model.gguf --ctx 4096
```

### 没有显卡时的干跑

下面这条命令不读 GPU，也不需要模型文件。20 GiB、40 层、GQA（40 头 / 8 个 KV 头）是假设出来的形状；`--model-gib` 会把体积均匀拆到各层，并留出大约 2% 当 token embedding、1% 当输出层。真实 GGUF 会改用文件里的张量大小。

```powershell
py -3 -m fitvram plan --vram-mib 8192 --vram-reserve-mib 1024 --ram-mib 32768 --ram-reserve-mib 8192 --model-gib 20 --layers 40 --embd 5120 --heads 40 --kv-heads 8 --ctx 4096 --no-moe-cache
```

在开发机上的输出是：

```text
fitvram 卸载方案  tier=vram+ram
  一部分权重在显存，其余预计能留在内存里
  模型: synthetic  架构 synthetic  40 层  权重 20.00 GiB
  显存预算: 7.00 GiB（预留 1.00 GiB）
  显存占用估算: 权重 6.51 GiB + KV 208.0 MiB
  内存预算: 24.00 GiB
  内存占用估算: CPU 权重 13.49 GiB + CPU KV 432.0 MiB
  固态分页: 0.0 MiB
  上下文: 4096
  llama.cpp: -ngl 14（重复层 13/40 在显存，输出层 在显存）  --load-mode mmap
```

也就是：8 GB 显卡留 1 GB 余量后，大约 13 个重复层加输出层进显存，其余约 13.5 GB 权重预计放在 24 GB 的内存预算里，不需要从固态分页。`-ngl 14` 里有 1 个槽位是输出层，所以重复层是 13 而不是 14。

换成真实文件时把 `--model-gib ...` 换成 `--model D:\models\your-model.gguf`，并去掉 `--layers`、`--embd`、`--heads`。想看 JSON 就加 `--json`。

## 常用参数

| 参数 | 作用 |
| --- | --- |
| `--ctx` | 上下文长度，默认 4096。大于模型元数据里的上下文时会先降下来，除非加 `--allow-over-context`。 |
| `--no-shrink-ctx` | KV 放不下时失败，而不是自动减小上下文。 |
| `--vram-mib` / `--vram-free-mib` | 覆盖检测到的总显存和空闲显存，单位 MiB。 |
| `--ram-mib` / `--ram-free-mib` | 覆盖总内存和可用内存。 |
| `--vram-reserve-mib` / `--ram-reserve-mib` | 覆盖预留。显存不足就加大显存预留，不要先把它降到 0。 |
| `--n-gpu-layers` | 固定 llama.cpp 的 `-ngl`，整数或 `all`。 |
| `--cpu-moe` / `--no-cpu-moe` | 强制或禁止把专家权重留在 CPU。默认在两种方案里选固态压力更小、稠密层更多留在显存的一种。 |
| `--moe-cache-mib` / `--no-moe-cache` | 专家留在 CPU 时，用剩余显存做一块热专家缓存。默认最多 2048 MiB。 |
| `--mlock` | 在 CPU 侧放得进内存时使用 `--load-mode mmap+mlock`。 |
| `--load-mode` | 直接指定 `mmap`、`mmap+mlock`、`mlock`、`none`、`dio` 或 `auto`。 |
| `--cache-type-k` / `--cache-type-v` | KV 类型，默认 `f16`。`q8_0` 或 `q4_0` 能缩小 KV，量化类型会附带 `-fa on`。 |
| `--no-kv-offload` | KV 全部放在内存里。 |
| `--upstream-fit` | `-ngl auto` 且 `--fit on`，加载模式仍由 fitvram 选择。 |
| `--force` | `run` 在超出预算时仍然启动。 |

多卡时只按**空闲显存最大的一张**做预算，并在说明里写上 `single-gpu-budget`。要只用某一张卡，先设置 `CUDA_VISIBLE_DEVICES`。跨卡切分（`-sm`、`--tensor-split`）需要你自己加在 `--` 后面，本工具不会假装已经算过切分之后的每张卡。

## 限制

- 数字是估算。CUDA 图、碎片和桌面合成器的占用没有逐项测量。仍然 OOM 时，加大 `--vram-reserve-mib`、降低 `--ctx`，或改用更小的量化权重。
- KV cache 不能从 GGUF 分页。上下文很大而显存和内存都小时，方案会是 `unfittable`。
- 滑动窗口只在说明里提示。估算仍按完整上下文计算 KV，宁可偏大。
- 单卡预算。多卡不会自动相加，避免一张卡装不下一层时还报成功。
- 专家是否活跃，取决于 GGUF 里的 `expert_count` 和 `expert_used_count`。缺了这两个字段时按 100% 活跃估算。
- Windows 上的 `mlock` 不可靠。默认是 `mmap`。
- `setup.ps1` 不校验压缩包的校验和。文件经 HTTPS 来自 ggml-org/llama.cpp 的 GitHub Releases。需要核对时，用发布页上的文件名和大小自己比较。
- 开发时的自动化测试**没有**在真实的 Windows + NVIDIA 机器上跑过推理。测试用模拟的显存、内存和模型大小检查规划器，并检查脚本和文档是否齐全。请在你自己的电脑上按本文安装后再加载真实模型。

## 原创部分与上游

| | 来源 |
| --- | --- |
| 推理、CUDA 内核、GGUF、内存映射、`-ngl`、`--load-mode`、`--cpu-moe`、`--fit` | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)，MIT。安装脚本下载其 Windows x64 CUDA 构建，标签 b13007。本仓库不包含这份源码，也不改它的许可证。 |
| 显存和内存检测、按张量和层槽位做的三层规划、MoE 是否留在 CPU 的选择、Windows 安装与启动脚本、这份说明 | fitvram 原创，MIT。 |
| 模型权重 | 不属于本项目。请自行获取你有权使用的 GGUF。 |

llama.cpp 的命令行会随标签变化。若新版本报参数无效，用 `-Tag` 回到 b13007，或只把新的 `llama-cli.exe` 通过 `-LlamaBin` 传进来并对照 `llama-cli.exe --help`。

## 开发与测试

需要 Python 3.10 或更新。不安装第三方包。

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

`tests/` 用假的 nvidia-smi 文本、`/proc/meminfo`、手写的 GGUF 文件头，以及直接给定的显存、内存和层大小。这里不下载 llama.cpp，也不需要 NVIDIA 设备。

## 许可证

本仓库原创代码以 [MIT](LICENSE) 授权，与 llama.cpp 的 MIT 许可证兼容。你另行下载的 llama.cpp 二进制文件和模型权重各自遵守其原许可证。
