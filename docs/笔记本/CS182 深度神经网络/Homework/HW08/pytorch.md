# PyTorch 笔记

来源：hw08 自编码器 notebook（q_autoencoder.ipynb）里遇到的不懂的地方。

---

## 一、Python 本身的语法

### 1. `enumerate`

单词意思是"逐个编号"。遍历列表时，同时给出"第几个"和"元素本身"。

```python
for layer_id, size in enumerate([5, 4]):
    print(layer_id, size)
# 0 5
# 1 4
```

常见用途：需要知道"现在是不是最后一个"时，用 `layer_id` 来判断。

### 2. 反转列表 `[::-1]`

切片的写法是 `[起点:终点:步长]`，步长写 −1 就是倒着走。

```python
[5, 4][::-1]    # [4, 5]
```

### 3. 星号 `*layers`

把列表拆开，变成一个个单独的参数。

```python
nn.Sequential(*[a, b, c])    # 等同于 nn.Sequential(a, b, c)
```

### 4. `self`

写在 class 里面的函数，第一个参数都是 `self`，代表"这个对象自己"。

```python
model = DenoisingAutoencoder(7, [5, 4], nn.ReLU)
model.train_step(x1, optimizer)
```

调用时只传了 `x1` 和 `optimizer`，Python 会自动把点号前面的 `model` 塞给 `self`。所以在函数里面，`self` 就是 `model`。

`self.noise_std`、`self.encoder`、`self.loss(...)` 都是"这个模型自己的某某东西"。

### 5. 继承

```python
class DenoisingAutoencoder(Autoencoder):
```

括号里写着 `Autoencoder`，表示继承它的全部内容。`Autoencoder` 里写过的 `forward`、`loss` 等，`DenoisingAutoencoder` 直接就有，不用再写一遍。

### 6. `=` 和 `+=`

- `=` 是覆盖
- `+=` 是累加

在循环里统计总数时必须用 `+=`。写成 `=` 的话，每一轮都会把之前的结果冲掉，最后只剩最后一轮的值。

```python
num_samples += x.shape[0]    # 对
num_samples = x.shape[0]     # 错，只留下最后一批的大小
```

### 7. 一个变量名只装一种东西

写 decoder 时踩过的坑：用同一个名字 `layers` 既装尺寸数字，又装网络层，结果互相干扰。

```python
sizes = self.hidden_sizes[::-1] + [self.input_size]   # 只装数字
layers = []                                           # 只装层
```

判断"是不是最后一层"时，要比的是尺寸列表的长度 `len(sizes)`（固定不变），不是 `len(layers)`（一直在变）。

---

## 二、搭网络

### 8. `nn.Linear`

nn = neural network（神经网络），Linear = 线性层。

```python
nn.Linear(4, 2)    # 输入 4 个数，输出 2 个数
```

里面存着一个 2×4 的矩阵 W 和一个长度为 2 的向量 b，算的是 Wx + b。

### 9. `nn.Sequential`

Sequential = 按顺序的。把一串层打包成一个整体，数据进去后依次通过每一层。

```python
layers = [nn.Linear(7, 5), nn.ReLU(), nn.Linear(5, 4)]
encoder = nn.Sequential(*layers)    # 7 → 5 → ReLU → 4
```

参数名里的数字是层在这一串里的位置。上面这个网络的参数叫 `encoder.0.weight` 和 `encoder.2.weight`，位置 1 是激活函数，没有参数，所以被跳过。

### 10. 激活函数放哪

层与层之间加，最后一层后面不加。最后一层的输出要能取负数，而 ReLU 会把负数全变成 0。

代码里写 `self.activation_cls()` 而不是直接写 `nn.ReLU()`，这样换激活函数时不用改代码。

### 11. `模型(输入)` 等于 `模型.forward(输入)`

这是 PyTorch 的固定规定，所有模型和层都遵守。

```python
self.encoder(x)      # 执行 encoder 的 forward(x)
self(x)              # 执行整个模型的 forward(x)
probe(feat)          # 执行那个线性层的 forward(feat)
```

原理：Python 里，`对象(参数)` 会被自动当成 `对象.__call__(参数)`（call = 调用）。PyTorch 在 `nn.Module` 里写好了 `__call__`，内容是"去执行 `forward`"。自己的类只要继承了 `nn.Module`，就自动带上这个功能。

```python
class A:
    def __call__(self, x):
        return x + 1

a = A()
a(5)             # 6
a.__call__(5)    # 6，和上一行是一回事
```

写成 `self.forward(x)` 也能跑，但习惯上都写 `self(x)`。

---

## 三、张量的形状和运算

### 12. 一批数据的形状

数据是一批一批送进去的，形状是 n × d：

- 第 0 维（行）：样本，共 n 个
- 第 1 维（列）：特征，共 d 个

```python
x.shape       # 比如 torch.Size([2, 7])
x.shape[0]    # 行数，也就是样本数
```

不知道形状时，直接打印：

```python
print(x.shape, z.shape, logits.shape)
```

### 13. `**`、`*` 和 `@`

| 写法 | 含义 |
|---|---|
| `a ** 2` | 每个元素各自平方 |
| `a * a` | 对应位置的元素相乘 |
| `a @ a` 或 `torch.matmul(a, a)` | 矩阵乘法（matmul = matrix + multiplication） |

`**` 和 `*` 都是逐元素运算。矩阵乘法必须用 `@` 或 `matmul`。

```python
a = torch.tensor([[1., 2.], [3., 4.]])
a ** 2    # [[1, 4], [9, 16]]
a @ a     # [[7, 10], [15, 22]]
```

### 14. `.sum()` 和 `.mean()`

```python
t.sum()         # 所有元素加成一个数
t.sum(dim=1)    # 每一行内部相加（dim = dimension，维度）
t.mean()        # 所有元素取平均
```

自编码器的 loss（对特征求和，对样本取平均）：

```python
n = x.shape[0]
out = torch.sum((x - x_hat) ** 2)
return out / n
```

### 15. 为什么不能用 `np.sum`

数据是 torch 张量，不是 numpy 数组。算完 loss 之后要执行 `loss.backward()` 求梯度，PyTorch 必须记录每一步运算，而只有 PyTorch 自己的运算才会被记录。numpy 的函数不记录梯度，要么报错，要么梯度链断掉。

规则：数据是 torch 张量，就用 torch 的函数。

### 16. `dim=1` 和 `dim=-1`

`-1` 表示最后一个维度，和 Python 列表的 `a[-1]` 是一回事。对于 n × d 的二维张量，最后一维就是第 1 维，所以 `dim=-1` 和 `dim=1` 一样。

### 17. `.item()`

item = 元素。把只含一个数的张量里的那个数取出来，变成普通的 Python 数字。

```python
a = (pred == y).sum()
a           # tensor(2)
a.item()    # 2
```

只能用在恰好含一个数的张量上。

### 18. `.to(device)`

把数据搬到模型所在的设备上（GPU 或 CPU）。数据和模型必须在同一个设备上才能算。

```python
x, y = x.to(device), y.to(device)
```

---

## 四、随机数

### 19. `torch.randn_like(x)`

randn = random + normal（正态分布），like = 形状和 x 一样。

生成一个和 x 同样大小的张量，每个数都是从标准正态分布（均值 0、标准差 1）里抽的。这是它的定义。实际抽出的一批数，均值和标准差只是接近 0 和 1。

想要别的标准差，就乘上去（std = standard deviation，标准差）：

```python
noise = torch.randn_like(x) * self.noise_std    # 均值 0，标准差 noise_std
```

一组数全部乘以 0.5，标准差也乘以 0.5，均值 0 × 0.5 还是 0。

### 20. `torch.rand_like(x)`

没有 n，所以不是正态分布，而是从 0 到 1 之间均匀地抽。

用它造随机 mask（prob = probability，概率）：

```python
mask = torch.rand_like(x) < self.mask_prob
```

一个 0 到 1 之间均匀抽的数，小于 0.25 的概率正好是 25%。结果是一个 True / False 的矩阵，每个位置各自独立地有 25% 的概率是 True。

### 21. `masked_fill`

masked + fill：把 mask 为 True 的位置填成指定的值。

```python
x_masked = x.masked_fill(mask, 0)
```

它不改动 x 本身，而是返回一个新的张量。不要写成 `x[mask] = 0`，那样会把原始的 x 改掉，而后面算 loss 还要用原始的 x。

---

## 五、三种自编码器的 train_step

三者只有"送进网络的输入"不同，算 loss 时比的都是原始的、干净的 x。

```python
# 普通
x_hat = self(x)

# 去噪（denoising）
noise = torch.randn_like(x) * self.noise_std
x_hat = self(x + noise)

# 遮盖（masked）
mask = torch.rand_like(x) < self.mask_prob
x_hat = self(x.masked_fill(mask, 0))

# 之后都一样
loss = self.loss(x, x_hat)
```

---

## 六、分类器和准确率

### 22. 两条路线

| | 路线 | 输出 | 和谁比 |
|---|---|---|---|
| 重构 | x → encoder → z → decoder | x′（还原出的输入） | x |
| 分类 | x → encoder → z → classifier | 每个类别的分数 | y |

decoder 输出的不是类别，所以算分类准确率要用 classifier。

### 23. classifier 是什么

就是一个线性层，也叫线性探针（linear probe）：

```python
classifier = nn.Linear(4, 2)    # 输入 z 的 4 个数，输出 2 个类别的分数
```

对每个样本，它给每个类别算一个分数，哪个分数高就预测是哪个类别。这些分数叫 logits。

### 24. 各变量的形状（一批 200 个样本，输入 7 维，z 是 4 维，2 个类别）

| 变量 | 形状 | 含义 |
|---|---|---|
| `x` | 200 × 7 | 样本 |
| `z` | 200 × 4 | 压缩后的表示 |
| `logits` | 200 × 2 | 每个样本 2 个分数，行是样本，列是类别 |
| `pred` | 200 | 每个样本预测的类别 |
| `y` | 200 | 每个样本正确的类别 |

### 25. 算准确率的代码

```python
x, y = x.to(device), y.to(device)
z = self.model.encode(x)
out = classifier(z)
pred = out.argmax(dim=-1)
num_correct += (pred == y).sum().item()
num_samples += x.shape[0]
```

`argmax` = argument of the maximum，最大值所在的位置。`dim=-1` 表示在每一行内部比较，找出分数最高的是第几个。

用 3 个样本走一遍：

```
logits = [[ 1.2, -0.3],
          [ 0.1,  0.8],
          [-0.5, -0.2]]

pred      = [0, 1, 1]              每行最大值的位置
y         = [0, 1, 0]              正确答案
pred == y = [True, True, False]
.sum()    = 2                      True 当 1，False 当 0
.item()   = 2                      变成普通数字
```

所有批都算完后，`num_correct / num_samples * 100` 就是准确率的百分比。
