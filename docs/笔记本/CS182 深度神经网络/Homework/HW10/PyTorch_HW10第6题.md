# PyTorch 零基础笔记（HW10 第 6 题用到的，加上常见的）

每个用法都按同一个顺序写：**名字的来历 → 括号里填什么 → 做什么 → 形状怎么变 → 小例子 → 这道题里用在哪**。

笔记里所有例子的输出都实际运行过。

## 目录

1. 先记住的三个习惯
2. 张量是什么：形状、维度编号、类型、设备
3. 造一个张量
4. 取出一部分：切片
5. 改形状
6. 重复
7. 计算
8. 广播：形状不同的张量怎么一起算
9. mask：把某些位置换掉
10. 设备：CPU 和 GPU
11. 层：`nn.Module` 那一套
12. 这道题里用到的 Python 语法
13. 缩写对照表
14. 常见报错对照表
15. 附：这道题四格的完整代码

---

## 1. 先记住的三个习惯

**习惯一：不确定就打印。** 大部分问题出在形状或设备上。

```python
print(x.shape)     # 形状
print(x.device)    # 在 CPU 还是 GPU
```

**习惯二：报错先看最后一行。** 最后一行说出了什么错，带 `--->` 箭头的行说是哪一行出的错。

**习惯三：两个张量要一起算时，把形状靠右对齐写出来。** 见第 8 节。

---

## 2. 张量是什么

**名字**：tensor，张量。就是"多维的数字表"。

| 维数 | 是什么 | 例子的形状 |
|---|---|---|
| 0 维 | 一个数 | `[]` |
| 1 维 | 一串数（向量） | `[5]` |
| 2 维 | 一张表（矩阵） | `[2, 3]`，2 行 3 列 |
| 3 维 | 很多张表摞在一起 | `[7, 2, 3]`，7 张 2×3 的表 |

### 形状：`x.shape`、`x.size()`、`x.size(i)`

- **名字**：shape 是形状，size 是大小。
- **做什么**：`x.shape` 和 `x.size()` 一样，都给出每一维有多大。`x.size(i)` 只取第 `i` 维的大小，结果是一个普通整数。

```python
x = torch.tensor([[1, 2, 3],
                  [4, 5, 6]])
x.shape        # torch.Size([2, 3])
x.size()       # torch.Size([2, 3])
x.size(0)      # 2
x.size(-1)     # 3
```

可以一次把几个数都取出来：

```python
bsz, seq_len = x.size()      # bsz 是 2，seq_len 是 3
```

- **这道题里**：`bsz, tgt_len, d_model = q.size()`，`d_head = q.size(-1)`，`scores.size(1)`。

### 维度的编号

- **名字**：dim 是 dimension，维度。
- 从 **0** 开始数。负数表示从后往前数。

对形状 `[n, tgt_len, src_len]`：

| 编号 | 也可以写成 | 是哪一维 |
|---|---|---|
| 0 | -3 | `n` |
| 1 | -2 | `tgt_len` |
| 2 | -1 | `src_len` |

`-1` 永远是最后一维，`-2` 永远是倒数第二维。

### 类型：`x.dtype`

- **名字**：dtype 是 data type，数据类型。

| 类型 | 是什么 | 怎么转过去 |
|---|---|---|
| `torch.float32` | 小数 | `x.float()` |
| `torch.int64` | 整数 | `x.long()` |
| `torch.bool` | 真假值 | `x.bool()` |
| `torch.uint8` | 0 到 255 的小整数，题目里叫 byte | `x.byte()` |

### 设备：`x.device`

见第 10 节。

---

## 3. 造一个张量

### `torch.tensor(数据)`

- **做什么**：把写出来的数字变成张量。

```python
torch.tensor([[1, 2, 3], [4, 5, 6]])     # 形状 [2, 3]
```

### `torch.zeros(形状)`、`torch.ones(形状)`

- **名字**：zeros 是零，ones 是一。
- **括号里填**：每一维的大小。
- **做什么**：造一个全是 0（或全是 1）的张量。

```python
torch.zeros(2, 3)
# tensor([[0., 0., 0.],
#         [0., 0., 0.]])
torch.ones(2)
# tensor([1., 1.])
```

### `torch.arange(n)`

- **名字**：a + range，按范围排出一串数。
- **括号里填**：一个整数 `n`。
- **做什么**：造出 `0, 1, 2, ..., n-1`。

```python
torch.arange(5)      # tensor([0, 1, 2, 3, 4])
```

- **这道题里**：`make_positions` 里生成位置编号。

### `torch.randn(形状)`

- **名字**：rand 是 random（随机），n 是 normal（正态分布）。
- **做什么**：造一个指定形状的随机数张量。测试里用它造假数据。

```python
torch.randn(2, 3).shape      # torch.Size([2, 3])
```

### `torch.triu(矩阵, k)`

- **名字**：tri 是 triangle（三角），u 是 upper（上）。上三角。
- **括号里填**：一个矩阵，和一个数 `k`。
- **做什么**：只保留右上三角，其余变成 0。`k=1` 表示对角线也不要，只留对角线上方。

```python
torch.triu(torch.ones(3, 3), 1)
# tensor([[0., 1., 1.],
#         [0., 0., 1.],
#         [0., 0., 0.]])
```

### `x.fill_(值)`

- **名字**：fill 是填。末尾的下划线 `_` 表示"直接改 `x` 本身"，PyTorch 里带下划线结尾的函数都是这个意思。
- **做什么**：把 `x` 里所有的数都换成这个值。

### `float("-inf")`

- **名字**：inf 是 infinity，无穷。
- **做什么**：Python 里写负无穷的方式。

### 把上面几个合起来：notebook 里的 `future_mask`

```python
future_mask = torch.triu(torch.zeros([1024, 1024]).fill_(float("-inf")), 1)
```

从里往外读：造一张全 0 的表，全部填成负无穷，再只保留对角线上方。结果是右上三角为负无穷，其余为 0：

```python
future_mask[:3, :3]
# tensor([[0., -inf, -inf],
#         [0., 0., -inf],
#         [0., 0., 0.]])
```

### `x.new_zeros(形状)`、`x.clone()`

- **做什么**：`new_zeros` 造一个全 0 的张量，类型和设备都跟 `x` 一样。`clone` 是把 `x` 原样复制一份。
- **这道题里**：`Transformer.forward` 里造 decoder 的输入时用到（已经写好的部分）。

---

## 4. 取出一部分：切片

- **名字**：slice，切片。
- **写法**：方括号里每一维写一项，用逗号隔开。

| 写法 | 意思 |
|---|---|
| `3` | 只取第 3 个 |
| `:` | 这一维全要 |
| `:a` | 从头取前 `a` 个 |
| `a:` | 从第 `a` 个取到最后 |
| `:-1` | 除了最后一个都要 |

```python
t = torch.arange(12).view(3, 4)
# tensor([[ 0,  1,  2,  3],
#         [ 4,  5,  6,  7],
#         [ 8,  9, 10, 11]])

t[0]           # tensor([0, 1, 2, 3])          第 0 行
t[-1]          # tensor([ 8,  9, 10, 11])      最后一行
t[:, 0]        # tensor([0, 4, 8])             第 0 列
t[:2, :3]      # 前 2 行、前 3 列
# tensor([[0, 1, 2],
#         [4, 5, 6]])
t[:, 1:]       # 每行去掉第一个
t[:, :-1]      # 每行去掉最后一个
```

- **这道题里**：`future_mask[:scores.size(1), :scores.size(2)]`，从大表里切出左上角需要的那一块。

---

## 5. 改形状

这一组函数都不改变里面的数，只改变怎么排。

### `x.view(新形状)`

- **名字**：view，看、视角。数据不动，换一种方式去看它。
- **括号里填**：新形状每一维的大小。总个数必须和原来相同。可以有一个 `-1`，表示"这一维让 PyTorch 自己算"。
- **做什么**：把同一串数按原来的顺序重新分组。它不懂每一维的含义，只管分组。

```python
a = torch.arange(12)
a.view(3, 4)
# tensor([[ 0,  1,  2,  3],
#         [ 4,  5,  6,  7],
#         [ 8,  9, 10, 11]])
a.view(2, 2, 3)
# tensor([[[ 0,  1,  2],
#          [ 3,  4,  5]],
#         [[ 6,  7,  8],
#          [ 9, 10, 11]]])
a.view(2, -1).shape      # torch.Size([2, 6])，-1 被算成 6
```

- **这道题里**：`.view(bsz, tgt_len, self.n_heads, self.d_head)`，把最后一维 `d_model` 拆成 `n_heads` 和 `d_head` 两维。

### `x.reshape(新形状)`

- **名字**：re + shape，重新定形状。
- **括号里填**：和 `view` 一样。
- **做什么**：和 `view` 一样。区别只有一个：`transpose` 之后用 `view` 会报错，用 `reshape` 不会。

```python
y = torch.arange(6).view(2, 3)
y.transpose(0, 1).view(6)        # 报错
y.transpose(0, 1).reshape(6)     # tensor([0, 3, 1, 4, 2, 5])
```

- **记法**：分不清就一律用 `reshape`。
- **这道题里**：`q.reshape(bsz * self.n_heads, tgt_len, self.d_head)`，把 `bsz` 和 `n_heads` 合并成一维。

### `x.transpose(i, j)`

- **名字**：transpose，转置。
- **括号里填**：两个维度的编号。
- **做什么**：交换这两维。

```python
y = torch.arange(6).view(2, 3)
# tensor([[0, 1, 2],
#         [3, 4, 5]])
y.transpose(0, 1)
# tensor([[0, 3],
#         [1, 4],
#         [2, 5]])
```

| 写法 | 效果 |
|---|---|
| `k.transpose(-2, -1)` | 交换最后两维，就是矩阵的转置 |
| `x.transpose(1, 2)` | 交换第 1、2 维 |

- **这道题里**：`k.transpose(-2, -1)` 得到 K 的转置；`.transpose(1, 2)` 把 head 那一维挪到前面或挪回去。

### `x.unsqueeze(i)` 和 `x.squeeze(i)`

- **名字**：squeeze 是挤压，un 是"反过来"。unsqueeze 是撑开一维，squeeze 是挤掉一维。
- **括号里填**：一个维度的编号。
- **做什么**：`unsqueeze(i)` 在第 `i` 维的位置插入一个大小为 1 的维度。`squeeze(i)` 把第 `i` 维那个大小为 1 的维度去掉。

对形状 `[2, 3]` 的张量：

| 写法 | 结果的形状 |
|---|---|
| `x.unsqueeze(0)` | `[1, 2, 3]` |
| `x.unsqueeze(1)` | `[2, 1, 3]` |
| `x.unsqueeze(2)` 或 `x.unsqueeze(-1)` | `[2, 3, 1]` |
| `x.unsqueeze(1).squeeze(1)` | `[2, 3]`，变回原样 |

- **用途**：让两个张量的维数对上，好做广播（第 8 节）。
- **这道题里**：`key_padding_mask.bool().unsqueeze(1)`，把 `[n, src_len]` 变成 `[n, 1, src_len]`。

### 常见但这道题没用到的

| 函数 | 名字 | 做什么 |
|---|---|---|
| `x.permute(2, 0, 1)` | permute，重新排列 | 一次重排所有维度。形状 `[2, 3, 4]` 变成 `[4, 2, 3]`。`transpose` 只能换两维，它能换任意多维 |
| `x.flatten()` | flatten，压平 | 压成一维。`[2, 3, 4]` 变成 `[24]` |
| `x.contiguous()` | contiguous，连续的 | 把数据按现在的顺序重新排好。`transpose` 之后想用 `view`，就先 `.contiguous()`。直接用 `reshape` 更省事 |

---

## 6. 重复

### `x.repeat(次数, 次数, ...)`

- **名字**：repeat，重复。
- **括号里填**：**张量有几维就填几个数**，第几个数管第几维，表示这一维重复几次。填 1 表示不变。
- **形状**：每一维的大小乘上对应的数。
- **怎么重复**：整块内容接着再排一遍。

```python
x = torch.tensor([[1, 2, 3],
                  [4, 5, 6]])
x.repeat(2, 1)       # 行重复 2 次，列不变，形状 [4, 3]
# tensor([[1, 2, 3],
#         [4, 5, 6],
#         [1, 2, 3],
#         [4, 5, 6]])
x.repeat(1, 2)       # 行不变，列重复 2 次，形状 [2, 6]
# tensor([[1, 2, 3, 1, 2, 3],
#         [4, 5, 6, 4, 5, 6]])
```

填的数比维数多时，先在最前面补维度再重复：

```python
p = torch.arange(5)      # 形状 [5]
p.repeat(2)              # tensor([0, 1, 2, 3, 4, 0, 1, 2, 3, 4])，形状 [10]
p.repeat(2, 1)           # 形状 [2, 5]
# tensor([[0, 1, 2, 3, 4],
#         [0, 1, 2, 3, 4]])
```

- **这道题里**：`make_positions` 里的 `positions.repeat(bsz, 1)`。

### `x.repeat_interleave(次数, dim=哪一维)`

- **名字**：repeat（重复）+ interleave（穿插）。
- **括号里填**：一个次数，再用 `dim=` 指明沿哪一维。
- **怎么重复**：每一行原地连抄几遍。

```python
x.repeat_interleave(2, dim=0)
# tensor([[1, 2, 3],
#         [1, 2, 3],
#         [4, 5, 6],
#         [4, 5, 6]])
```

和 `repeat(2, 1)` 对比：行数相同，顺序不同。`repeat` 是 1、2、1、2，`repeat_interleave` 是 1、1、2、2。

- **这道题里**：`key_padding_mask.repeat_interleave(self.n_heads, dim=0)`。每个句子的那行 mask 抄 `n_heads` 遍，而且同一个句子的几行挨在一起，和合并后数据的顺序一致。

### `x.expand(形状)`（常见）

- **名字**：expand，扩展。
- **做什么**：把大小为 1 的维度扩成更大，效果和 `repeat` 类似但不真的复制数据。`p.unsqueeze(0).expand(2, 5)` 和 `p.repeat(2, 1)` 结果相同。

---

## 7. 计算

### 基本运算符

对两个形状相同的张量，下面这些都是**对应位置的数**一对一地算：

```python
A = torch.tensor([[1., 2.], [3., 4.]])
B = torch.tensor([[5., 6.], [7., 8.]])
```

| 写法 | 意思 | 结果 |
|---|---|---|
| `A + B` | 对应位置相加 | `[[6, 8], [10, 12]]` |
| `A * B` | 对应位置相乘（不是矩阵乘法） | `[[5, 12], [21, 32]]` |
| `A / 2` | 每个数除以 2 | `[[0.5, 1], [1.5, 2]]` |
| `A ** 2` | 每个数平方 | `[[1, 4], [9, 16]]` |

`**` 是乘方。`x ** 0.5` 就是开平方，这道题里的 `d_head ** 0.5` 是根号 `d_head`。

### `torch.matmul(A, B)`，也写作 `A @ B`

- **名字**：mat 是 matrix（矩阵），mul 是 multiplication（乘法）。
- **括号里填**：两个张量。
- **做什么**：矩阵乘法。
- **形状**：`[p, m]` 乘 `[m, r]` 得到 `[p, r]`，中间的 `m` 必须相等。超过两维时，只把**最后两维**当矩阵乘，前面的维度表示有多少组，各算各的：`[n, p, m]` 乘 `[n, m, r]` 得到 `[n, p, r]`。

```python
torch.matmul(A, B)
# tensor([[19., 22.],
#         [43., 50.]])
```

和 `A * B` 完全不同：`*` 是对应位置相乘，`matmul` 是矩阵乘法。

- **这道题里**：`torch.matmul(q, k.transpose(-2, -1))` 算 QK 转置；`torch.matmul(weights, v)` 算权重乘 V。

### `torch.softmax(x, dim=哪一维)`，也写作 `F.softmax(x, dim=...)`

- **名字**：soft maximum，柔化的取最大。
- **括号里填**：一个张量，和 `dim=` 指明沿哪一维。
- **做什么**：把一组数变成一组加起来等于 1 的正数，原来越大的数得到的份额越大。
- **形状**：不变。

```python
s = torch.tensor([[1., 2., 3.],
                  [1., 1., 1.]])
torch.softmax(s, dim=-1)
# tensor([[0.0900, 0.2447, 0.6652],
#         [0.3333, 0.3333, 0.3333]])
```

`dim=-1` 表示沿最后一维，所以每一行加起来是 1。

两个要记的性质：

```python
torch.softmax(torch.tensor([1., 2., float("-inf")]), dim=-1)
# tensor([0.2689, 0.7311, 0.0000])       负无穷的位置得到 0

torch.softmax(torch.tensor([float("-inf")] * 3), dim=-1)
# tensor([nan, nan, nan])                 全是负无穷会得到 nan
```

- **这道题里**：`torch.softmax(scores, dim=-1)`，把分数变成 attention 权重。

### `F.relu(x)`

- **名字**：**Re**ctified **L**inear **U**nit。
- **做什么**：负数变成 0，正数不变。
- **形状**：不变。

```python
F.relu(torch.tensor([-2., 0., 3.]))      # tensor([0., 0., 3.])
```

`F` 是 `torch.nn.functional` 的简称，notebook 开头写了 `from torch.nn import functional as F`。

- **这道题里**：前馈网络里 `self.fc2(F.relu(self.fc1(x)))`。

### `x.sum()`、`x.mean()`（常见）

- **名字**：sum 是求和，mean 是平均。
- **括号里填**：不填就是对所有数算。填 `dim=i` 就是沿第 `i` 维算，这一维会消失。

```python
A.sum()            # tensor(10.)
A.sum(dim=0)       # tensor([4., 6.])     每一列加起来
A.sum(dim=1)       # tensor([3., 7.])     每一行加起来
A.mean()           # tensor(2.5000)
```

### `torch.cat([a, b], dim=哪一维)`（第 3 题里出现过）

- **名字**：cat 是 concatenate，拼接。
- **括号里填**：一个装着几个张量的列表，和沿哪一维拼。
- **形状**：这一维的大小相加，其余各维必须相同。`[2, 3]` 和 `[1, 3]` 沿第 0 维拼成 `[3, 3]`；`[2, 3]` 和 `[2, 4]` 沿第 1 维拼成 `[2, 7]`。

### `torch.einsum("字母规则", a, b)`（第 3 题和官方解答里出现过）

- **名字**：ein 是 Einstein（爱因斯坦），sum 是求和。
- **括号里填**：一个字符串，后面跟要算的张量。
- **规则**：每个字母代表一个维度。箭头左边写各个输入的维度，右边写输出的维度。左边有、右边没有的字母，会被相乘后加起来消掉。

```python
torch.einsum("ij,jk->ik", A, B)      # 和 A @ B 完全相同
```

`j` 在右边没有，所以沿 `j` 相乘再求和，这正是矩阵乘法。第 3 题里的 `"bd,dk->bk"` 是同样的道理。

### `torch.cumsum(x, dim=...)`（官方解答的 `make_positions` 里用到）

- **名字**：cum 是 cumulative（累积），sum 是求和。
- **做什么**：从头开始一路累加。

```python
torch.cumsum(torch.tensor([1, 1, 1, 0, 0]), dim=-1)      # tensor([1, 2, 3, 3, 3])
```

---

## 8. 广播：形状不同的张量怎么一起算

- **名字**：broadcasting，广播。
- **做什么**：两个形状不同的张量做加减乘除时，PyTorch 自动把小的那个复制成和大的一样。

**规则：把两个形状靠右对齐，一维一维地比。每一维必须满足下面之一：**

1. 两边大小相等
2. 其中一边是 1（它会被复制）
3. 其中一边没有这一维（当作 1）

都不满足就报错。PyTorch 只会这样机械地对齐，不会判断哪种对法更合理。

```python
a = torch.zeros(2, 3)                # 形状 [2, 3]
b = torch.tensor([10, 20, 30])       # 形状 [3]
a + b                                # 可以：3 对上了最后一维
# tensor([[10, 20, 30],
#         [10, 20, 30]])

c = torch.tensor([10, 20])           # 形状 [2]
a + c                                # 报错：2 对的是最后一维的 3
a + c.unsqueeze(1)                   # 可以：[2, 1] 对 [2, 3]
# tensor([[10, 10, 10],
#         [20, 20, 20]])
```

**这道题里的两处：**

```
scores:             [n, tgt_len, src_len]
padding mask:       [n,    1,    src_len]      中间的 1 被复制成 tgt_len 份
```

mask 原本是 `[n, src_len]`，缺的那一维在中间，所以必须手写 `unsqueeze(1)`。

```
scores:             [n, tgt_len, src_len]
future_mask 的切片：   [tgt_len, src_len]      前面缺的一维自动补上
```

缺的那一维在最前面，PyTorch 会自动补，所以这里不用 `unsqueeze`。

**记法**：缺的维在最前面可以不写，缺的维在中间或后面必须用 `unsqueeze` 自己补。

**注意**：矩阵乘法 `matmul` 不按这条规则，它按"最后两维当矩阵"的规则。

---

## 9. mask：把某些位置换掉

### `x.bool()`

- **名字**：bool 是 boolean（布尔），来自数学家 Boole。
- **做什么**：把数字变成真假值。0 变成 `False`，非 0 变成 `True`。

```python
torch.tensor([0, 0, 1]).bool()       # tensor([False, False,  True])
```

### `x == 值`、`x.eq(值)`

- **名字**：eq 是 equal，等于。
- **做什么**：逐个比较，相等的位置是 `True`。两种写法结果相同。

```python
m = torch.tensor([0, 0, 1])
m == 1          # tensor([False, False,  True])
m.eq(1)         # tensor([False, False,  True])
```

- **这道题里**：`input_ids.eq(self.pad_id)`，找出哪些位置是 pad（已经写好的部分）。

### `x.masked_fill(mask, 值)`

- **名字**：masked（被 mask 标出的）+ fill（填）。
- **括号里填**：一个真假值的 mask，和要填的值。mask 的形状要和 `x` 相同，或者能广播成相同。
- **做什么**：mask 为 `True` 的位置换成这个值，其余不变。
- **形状**：不变。

```python
sc = torch.tensor([[1., 2., 3.],
                   [4., 5., 6.]])
m = torch.tensor([0, 0, 1])
sc.masked_fill(m.bool(), float("-inf"))
# tensor([[1., 2., -inf],
#         [4., 5., -inf]])
```

mask 只有一行，被广播到了每一行上。

mask 必须是真假值类型。直接传 0/1 的数字会报错 `masked_fill_ only supports boolean masks`，所以要先 `.bool()`。

- **这道题里**：`scores.masked_fill(key_padding_mask.bool().unsqueeze(1), float("-inf"))`。

### 为什么填负无穷

softmax 之后，负无穷的位置权重正好是 0，等于"完全不关注"。必须在 softmax **之前**填。

### 两种 mask

| | padding mask | causal mask |
|---|---|---|
| 屏蔽什么 | pad 位置 | 排在后面的位置 |
| 形状 | `[n, src_len]`，每个句子一行 | `[tgt_len, src_len]`，所有句子共用 |
| 怎么加上去 | `masked_fill` | 直接相加（加 0 不变，加负无穷变负无穷） |
| 屏蔽的是 | 列（key） | 右上三角 |

规则：key 来自谁，就用谁的 padding mask。

---

## 10. 设备：CPU 和 GPU

- **名字**：device，设备。`cuda` 是英伟达 GPU 的计算平台，在 PyTorch 里看到 `cuda` 就读成 GPU。

CPU 和 GPU 各有各的内存。一个张量只能在其中一边，两个张量要一起算必须在同一边。

### `x.device`

```python
torch.arange(3).device       # cpu
```

在 GPU 上时会显示 `cuda:0`。

### `x.to(另一个张量)`

- **做什么**：把 `x` 变成和那个张量相同的类型，并搬到相同的设备上。
- **形状**：不变。

```python
torch.arange(3).to(torch.zeros(1)).dtype      # torch.float32，类型跟着变了
```

- **这道题里**：`future_mask[...].to(scores)` 和 `torch.arange(seq_len).to(input_ids)`。

### 谁需要 `.to(...)`

| 张量的来源 | 在哪 | 要不要 `.to(...)` |
|---|---|---|
| 作为参数传进来的，或由它们算出来的 | 跟着输入走 | 不用 |
| 模型里的层算出来的 | 跟着模型走 | 不用 |
| 自己用 `torch.arange`、`torch.zeros` 等新造的 | CPU | 要 |
| 函数外面事先造好的变量，比如 `future_mask` | CPU | 要 |

这类错的特点：在 CPU 上测试一切正常，一上 GPU 就报错。

---

## 11. 层：`nn.Module` 那一套

- **名字**：`nn` 是 neural network，神经网络。Module 是模块。

### 写一个层的固定格式

```python
class MultiheadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model)
        self.n_heads = n_heads

    def forward(self, q, k, v, key_padding_mask=None, causal=False):
        ...
        return 结果
```

| 部分 | 意思 |
|---|---|
| `class 名字(nn.Module):` | 定义一种层。括号里的 `nn.Module` 表示它继承了 PyTorch 提供的基础功能 |
| `__init__` | initialize，初始化。造这个层的时候自动运行一次。在这里**造**出它要用的零件 |
| `super().__init__()` | 先让 `nn.Module` 把它自己该准备的准备好。必须写，而且写在最前面 |
| `self.` | "这个层自己的"。存在 `self.` 下面的东西，在 `forward` 里才能用到 |
| `forward` | 向前算。每次有数据来的时候运行。在这里**用**那些零件 |

### 造和用是两回事

```python
attn = MultiheadAttention(128, 4)      # 类名加括号：造一个层，运行 __init__
out = attn(x, x, x)                    # 层加括号：运行 forward
```

**对一个层加括号，就是在运行它的 `forward`。** 原因是 `nn.Module` 里有一个 `__call__` 函数，Python 规定对象加括号时自动运行 `__call__`，而它会去调用 `forward`。写 `attn.forward(x, x, x)` 结果一样，但习惯上不这么写。

`__init__` 里造了什么，`forward` 里就要用上，否则它不起作用。

### `nn.Linear(输入维度, 输出维度)`

- **名字**：linear transformation，线性变换。也叫全连接层（fully connected，缩写 fc）。
- **括号里填**：造的时候填输入维度和输出维度。用的时候填一个张量。
- **做什么**：里面存着一个权重矩阵和一个偏置，算的是 `x @ weight.T + bias`。
- **形状**：只看最后一维。最后一维必须等于输入维度，变成输出维度，前面的维度都不动。

```python
lin = nn.Linear(3, 5)
lin(torch.zeros(3)).shape           # [5]
lin(torch.zeros(7, 3)).shape        # [7, 5]
lin(torch.zeros(2, 7, 3)).shape     # [2, 7, 5]
```

- **这道题里**：`q_proj`、`k_proj`、`v_proj`、`o_proj`、`fc1`、`fc2`、`lm_head`。

### `nn.Embedding(个数, 维度)`

- **名字**：embedding，嵌入。
- **括号里填**：造的时候填一共有多少个编号、每个编号对应多长的向量。用的时候填一个装着编号的整数张量。
- **做什么**：一张查找表。给它编号，它返回对应的向量。
- **形状**：在输入的形状后面多出一维。

```python
emb = nn.Embedding(10, 4)
emb(torch.tensor([1, 5, 5])).shape                  # [3, 4]
emb(torch.tensor([[1, 2, 3], [4, 5, 6]])).shape     # [2, 3, 4]
```

- **这道题里**：`emb_word` 按词的编号查向量，`emb_pos` 按位置的编号查向量。

### `nn.LayerNorm(维度)`

- **名字**：layer normalization，层归一化。缩写 ln。
- **做什么**：对每个向量单独处理，把它调整成平均值为 0、波动幅度为 1。
- **形状**：不变。

```python
ln = nn.LayerNorm(4)
ln(torch.tensor([[1., 2., 3., 4.],
                 [10., 20., 30., 40.]]))
# tensor([[-1.3416, -0.4472,  0.4472,  1.3416],
#         [-1.3416, -0.4472,  0.4472,  1.3416]])
```

两行原来差了 10 倍，处理后变得一样了。

- **这道题里**：每个小块最后的那一步，`self.self_attn_ln(...)` 等。

### `nn.Dropout(概率)`

- **名字**：drop out，丢掉。
- **做什么**：训练时随机把一部分数变成 0，其余的放大作为补偿。测试时什么都不做。
- **形状**：不变。

```python
dr = nn.Dropout(0.5)
dr(torch.ones(6))        # 比如 tensor([0., 0., 2., 0., 0., 0.])，每次不同
dr.eval()
dr(torch.ones(6))        # tensor([1., 1., 1., 1., 1., 1.])
```

- **这道题里**：每个小块的输出上各有一处，在加回输入之前。

### `nn.ModuleList([...])`

- **名字**：module 的 list，装层的列表。
- **做什么**：把很多个层放在一个列表里，可以用 `for` 依次取出来用。

```python
self.encoder_layers = nn.ModuleList([
    TransformerLayer(False, d_model, n_heads, d_ffn, p_drop)
    for _ in range(n_layers)
])
```

意思是造 `n_layers` 个 encoder 层放进列表。`[... for _ in range(n)]` 是 Python 的写法：把前面那个东西造 `n` 次。

### `nn.CrossEntropyLoss(ignore_index=-100)`

- **名字**：cross entropy，交叉熵。
- **做什么**：算预测和正确答案之间的 loss。`ignore_index=-100` 表示标签是 -100 的位置不计入，这就是 pad 位置被跳过的方式。

### `model.train()`、`model.eval()`、`torch.no_grad()`（常见）

| 写法 | 做什么 |
|---|---|
| `model.train()` | 切到训练模式。dropout 生效 |
| `model.eval()` | eval 是 evaluation（评估）。切到测试模式，dropout 不再丢数 |
| `with torch.no_grad():` | 这一段里不记录求梯度需要的信息，省内存。只在不训练时用 |

### 其他常见的

| 写法 | 做什么 |
|---|---|
| `x.item()` | 把只有一个数的张量变成普通的 Python 数字 |
| `x.tolist()` | 把张量变成普通的 Python 列表 |

---

## 12. 这道题里用到的 Python 语法

### 函数的参数

```python
def forward(self, x, padding_mask, encoder_out=None, encoder_padding_mask=None):
```

| 写法 | 意思 |
|---|---|
| `self` | 这个层自己。调用时不用传，自动带上 |
| `x`、`padding_mask` | 必须传的参数 |
| `encoder_out=None` | 可以不传。不传时它的值是 `None`（空） |

### 调用时的两种传法

```python
self.self_attn(x, x, x, padding_mask, causal=self.is_decoder)
```

| 方式 | 写法 | 怎么对应 |
|---|---|---|
| 按位置 | 只写值 | 第几个值给第几个参数 |
| 按名字 | `参数名=值` | 直接指定给哪个参数 |

按位置的必须写在前面，按名字的写在后面。

### `if`

```python
if key_padding_mask is not None:
    ...
if self.is_decoder:
    ...
else:
    ...
```

| 写法 | 意思 |
|---|---|
| `if 条件:` | 条件为真，才执行下面缩进的那几行 |
| `x is not None` | `x` 不是空的，即确实传了东西进来 |
| `if self.is_decoder:` | `is_decoder` 是 `True` 或 `False`，可以直接放在 `if` 后面 |
| `else:` | 上面的条件不成立时执行 |

缩进决定了哪些行属于 `if`。

### `for`

```python
for layer in self.encoder_layers:
    enc_state = layer(enc_state, enc_padding_mask)
```

从列表里依次取出每一个，每次都执行下面缩进的行。这里是让数据依次经过每一层。

### 数字运算

| 写法 | 意思 | 例子 |
|---|---|---|
| `//` | 整除，丢掉小数 | `7 // 2` 是 `3` |
| `/` | 普通除法 | `7 / 2` 是 `3.5` |
| `**` | 乘方 | `2 ** 3` 是 `8`，`9 ** 0.5` 是 `3.0` |

`self.d_head = d_model // n_heads` 用的是整除。

### 变量被重新赋值

```python
q = self.q_proj(q).view(...)
```

先算等号右边，用的是旧的 `q`；再把结果存回 `q` 这个名字，旧的值被替换掉。

### 点 `.`

`x.函数名(...)` 的意思是"对 `x` 做这个操作"。可以连着写，从左往右依次做：

```python
key_padding_mask.bool().unsqueeze(1)      # 先 bool，再 unsqueeze
```

---

## 13. 缩写对照表

| 缩写 | 全称 | 意思 |
|---|---|---|
| `nn` | neural network | 神经网络 |
| `F` | functional | `torch.nn.functional` 的简称 |
| `bsz` | batch size | 一次处理几个句子 |
| `src` | source | 源，这道题里指文档 |
| `tgt` | target | 目标，这道题里指摘要 |
| `len` | length | 长度 |
| `seq` | sequence | 序列 |
| `dim` | dimension | 维度 |
| `d_model` | dimension of model | 每个 token 的向量长度 |
| `d_head` | dimension of head | 每个 head 分到的长度 |
| `n_heads` | number of heads | head 的个数 |
| `n_layers` | number of layers | 层数 |
| `d_ffn` | dimension of ffn | 前馈网络中间那层的宽度 |
| `p_drop` | probability of dropout | 丢弃的概率 |
| `attn` | attention | 注意力 |
| `proj` | projection | 投影，指线性层 |
| `ln` | layer normalization | 层归一化 |
| `fc` | fully connected | 全连接层，即线性层 |
| `ffn` | feed-forward network | 前馈网络 |
| `emb` | embedding | 嵌入 |
| `pos` | position | 位置 |
| `ids` | identifiers | 编号 |
| `pad` | padding | 填充 |
| `eos` | end of sequence | 序列结束的符号 |
| `lm_head` | language model head | 最后给出预测的那个线性层 |
| `logits` | | softmax 之前的分数 |
| `enc` / `dec` | encoder / decoder | 编码器 / 解码器 |
| `mat` / `mul` | matrix / multiplication | 矩阵 / 乘法 |
| `triu` | triangle upper | 上三角 |
| `cat` | concatenate | 拼接 |
| `eq` | equal | 等于 |
| `inf` | infinity | 无穷 |
| `nan` | not a number | 算不出来的结果，比如 0 除以 0 |
| `cuda` | | 英伟达 GPU 的计算平台，读成 GPU |

---

## 14. 常见报错对照表

都是做这道题时实际遇到过的。

| 报错里的关键词 | 意思 | 常见原因 | 怎么办 |
|---|---|---|---|
| `NameError: name 'math' is not defined` | 找不到这个名字 | 没有 import，或者名字拼错 | 检查拼写；或换一种不依赖它的写法 |
| `AttributeError: module 'torch' has no attribute 'matual'` | torch 里没有这个东西 | 函数名拼错 | 检查拼写，应为 `matmul` |
| 编辑器里的黄色波浪线 | 这个名字没有定义 | 拼错（`casual` 和 `causal`、`score` 和 `scores`） | 把鼠标停上去看提示 |
| `The size of tensor a (6) must match the size of tensor b (4) at non-singleton dimension 2` | 第 2 维上一个是 6 一个是 4，对不上 | 广播时形状没对齐 | 把两个形状靠右对齐写出来，看哪一维不对 |
| `view size is not compatible with input tensor's size and stride` | 这里不能用 `view` | 前面刚做过 `transpose` | 换成 `reshape` |
| `masked_fill_ only supports boolean masks` | mask 必须是真假值 | 传的是 0/1 的数字 | 先 `.bool()` |
| `Expected all tensors to be on the same device ... cuda:0 and cpu` | 有的张量在 GPU，有的在 CPU | 新造的或函数外的张量没搬过去 | 加 `.to(某个已在正确设备上的张量)` |
| 结果里出现 `nan` | 算出了无意义的值 | softmax 的某一行全是负无穷 | 不要屏蔽整行 |
| 不报错，但测试不通过 | 算出来的数不对 | 加错了东西、mask 对错了位置 | 一行行打印形状，对照公式检查 |

读报错的方法：先看最后一行知道是什么错，再找带 `--->` 的行知道错在哪一行。

---

## 15. 附：这道题四格的完整代码

### 第一格：`scaled_dot_product_attention`

```python
def scaled_dot_product_attention(q, k, v, key_padding_mask=None, causal=False):
    d_head = q.size(-1)                                                  # 每个向量的长度
    scores = torch.matmul(q, k.transpose(-2, -1))/(d_head**0.5)          # [n, tgt_len, src_len]
    if key_padding_mask is not None:
      scores = scores.masked_fill(key_padding_mask.bool().unsqueeze(1), float("-inf"))
    if causal:
      scores = scores + future_mask[:scores.size(1), :scores.size(2)].to(scores)
    weights = torch.softmax(scores, dim = -1)                            # 每行加起来是 1
    return torch.matmul(weights, v)                                      # [n, tgt_len, d_head]
```

### 第二格：`MultiheadAttention.forward`

```python
    def forward(self, q, k, v, key_padding_mask=None, causal=False):
        # 过线性层，切成多个 head，把 head 挪到前面：[bsz, n_heads, 长度, d_head]
        bsz, tgt_len, d_model = q.size()
        q = self.q_proj(q).view(bsz, tgt_len, self.n_heads, self.d_head).transpose(1, 2)
        bsz, src_len, d_model = k.size()
        k = self.k_proj(k).view(bsz, src_len, self.n_heads, self.d_head).transpose(1, 2)
        bsz, src_len, d_model = v.size()
        v = self.v_proj(v).view(bsz, src_len, self.n_heads, self.d_head).transpose(1, 2)

        # 把 bsz 和 n_heads 合并成一维：[bsz * n_heads, 长度, d_head]
        q = q.reshape(bsz * self.n_heads, tgt_len, self.d_head)
        k = k.reshape(bsz * self.n_heads, src_len, self.d_head)
        v = v.reshape(bsz * self.n_heads, src_len, self.d_head)

        # mask 的每一行抄 n_heads 遍：[bsz * n_heads, src_len]
        if key_padding_mask is not None:
            key_padding_mask = key_padding_mask.repeat_interleave(self.n_heads, dim=0)

        o = scaled_dot_product_attention(q, k, v, key_padding_mask, causal)

        # 把 head 拼回去，再过最后的线性层
        o = o.view(bsz, self.n_heads, tgt_len, self.d_head)      # 拆回四维
        o = o.transpose(1, 2)                                    # [bsz, tgt_len, n_heads, d_head]
        o = o.reshape(bsz, tgt_len, d_model)                     # 合并最后两维
        return self.o_proj(o)
```

### 第三格：`TransformerLayer.forward`

每一块都是三行：算，dropout，加回这一块的输入并 LayerNorm。

```python
    def forward(self, x, padding_mask, encoder_out=None, encoder_padding_mask=None):
        out = self.self_attn(x, x, x, key_padding_mask = padding_mask, causal = self.is_decoder)
        out = self.self_attn_drop(out)
        x = self.self_attn_ln(x + out)

        if self.is_decoder:
          out = self.cross_attn(x, encoder_out, encoder_out, key_padding_mask = encoder_padding_mask)
          out = self.cross_attn_drop(out)
          x = self.cross_attn_ln(x + out)

        out = self.fc2(F.relu(self.fc1(x)))
        out = self.ffn_drop(out)
        x = self.ffn_ln(x + out)
        return x
```

`x` 始终存着"到目前为止最新的结果"，所以每一块里的 `x + out` 加回的都是这一块自己的输入。

### 第四格：`make_positions`

```python
    def make_positions(self, input_ids, padding_mask):
        bsz, seq_len = input_ids.size()
        positions = torch.arange(seq_len).to(input_ids)      # [0, 1, ..., seq_len-1]，和 input_ids 同设备
        return positions.repeat(bsz, 1)                      # [bsz, seq_len]
```

### 四格之间的关系

```
Transformer（整个模型）
└── TransformerLayer（一层）
    ├── MultiheadAttention，用作 self-attention
    │   └── scaled_dot_product_attention
    ├── MultiheadAttention，用作 cross-attention（只有 decoder 层有）
    │   └── scaled_dot_product_attention
    └── 前馈网络（fc1、relu、fc2）
```
