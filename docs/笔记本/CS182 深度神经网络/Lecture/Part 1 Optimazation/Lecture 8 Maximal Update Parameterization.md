# 0. 前言
## 为什么这一讲选择 RMS 作为基础？

这节课讨论的是 **network width 改变时，feature 和 update 的尺度会不会失控**。这里选择 RMS，而不是直接用 $L_2$ / spectral norm，是因**RMS 会把维度变多本身带来的 $\sqrt d$ 放大去掉，更直接地衡量每个 coordinate 的典型大小。**

例如，如果

$$
x=(1,1,\dots,1)\in\mathbb R^d,
$$

那么

$$
\|x\|_2=\sqrt d,
$$

所以随着 width $d$ 增大，$L_2$ norm 会自然变大。但这不代表每个 feature coordinate 真的爆炸了，因为每个 coordinate 仍然只是 $1$。

RMS 是：

$$
\|x\|_{\mathrm{RMS}}
=
\frac{\|x\|_2}{\sqrt d}
=1.
$$

所以 RMS 更适合回答**网络变宽以后，每个 neuron / feature coordinate 的典型 magnitude 有没有改变？**同理，对 matrix，RMS-to-RMS induced norm 是

$$
\|W\|_{\mathrm{RMS}\to\mathrm{RMS}}
=
\sqrt{\frac{d_{\mathrm{in}}}{d_{\mathrm{out}}}}\|W\|_2.
$$

它衡量的是：

> **输入 vector 的典型 coordinate 大小时，经过 $W$ 后，输出 vector 的典型 coordinate magnitude 最多会被放大多少倍。**

这就是为什么 spectral norm 本身可能随着 layer shape 改变而变大，但并不一定意味着网络真的“爆炸”。Spectral norm 衡量的是总 $L_2$ 长度的最大放大倍数，而输出维度增加时，总 $L_2$ 长度本来就可能因为 coordinate 数量变多而增长。

因此这一讲选择 RMS / RMS-to-RMS 作为 width scaling 的基准：

$$
\boxed{
\text{RMS 关注每个 coordinate 的典型 scale，而不是维度增加带来的总长度增长}
}
$$

这也是为什么 $\mu$P 会用

$$
\|h_l\|_{\mathrm{RMS}}=\Theta(1)
$$

和

$$
\|\Delta h_l\|_{\mathrm{RMS}}=\Theta(1)
$$

作为核心目标：它关心的是网络 width 改变后，**每个 feature coordinate 的量级和每次 feature update 的量级是否仍然保持稳定**。

---

## 1. $\mu$P 的第一层意思：同一个“预算”，不同 layer 自动得到不同 spectral scale

从 RMS-to-RMS constraint 出发：

$$
\boxed{
\|\Delta W\|_{\mathrm{RMS}\to\mathrm{RMS}}
\le \gamma
}
$$

而我们已经知道：

$$
\|\Delta W\|_{\mathrm{RMS}\to\mathrm{RMS}}
=
\sqrt{\frac{d_{\mathrm{in}}}{d_{\mathrm{out}}}}
\|\Delta W\|_2.
$$

所以：

$$
\sqrt{\frac{d_{\mathrm{in}}}{d_{\mathrm{out}}}}
\|\Delta W\|_2
\le \gamma
$$

等价于

$$
\boxed{
\|\Delta W\|_2
\le
\gamma
\sqrt{\frac{d_{\mathrm{out}}}{d_{\mathrm{in}}}}
}
$$

注意：

- $\gamma$ 是 **RMS-to-RMS budget**；
- 它不是 spectral norm budget；
- 不同 layer 的 $d_{\mathrm{in}},d_{\mathrm{out}}$ 不同，所以同一个 $\gamma$ 会对应不同的 spectral-norm scale。

因此，通过 RMS-to-RMS norm，我们可以跨 layer 共享一个 hyperparameter，但实际效果会由于 $d_{in}\ 和\ d_{out}$ 而自动 layer-specific。

---

## 2. SignSGD / Adam：为什么 learning rate 要按 $1/d_{\mathrm{in}}$ 缩放？

!!! warning "前情提要"
    上节课只讲了 vector 的 SignSDG，这节课跳到了矩阵的 signSGD。矩阵的 SignSGD 用的也是 $L_{\infty}$，而且这里的 $L_{\infty}$ 是把整个 $\Delta W$ 展开成一个 vector 然后执行 $L_{\infty}$，所以跟 vector 的 $L_{\infty}$ 没有任何区别，就是整个 $\Delta W$ 中最大的元素不能超过 $\eta$

SignSGD（以及把 Adam 简化成 elementwise sign update 的视角）写成：

$$
W_{t+1}
=
W_t-\eta\,\operatorname{sign}(\nabla_W L).
$$

定义：

$$
S=\operatorname{sign}(\nabla_WL),
$$

所以：

$$
\boxed{
\Delta W=-\eta S
}
$$

目标是控制：

$$
\boxed{
\|\Delta W\|_{\mathrm{RMS}\to\mathrm{RMS}}
\le \gamma
}
$$

#### 2.0 记号与推导路线

- 这里只考虑 batch size $=1$，也就是只有一个样本。
- 输入 $x$ 有 $d_{\mathrm{in}}$ 个分量，输出 $y$ 有 $d_{\mathrm{out}}$ 个分量。
- $W$ 是 $d_{\mathrm{out}}\times d_{\mathrm{in}}$ 的矩阵，$y=Wx$，写成分量是：

$$y_i=\sum_{j=1}^{d_{\mathrm{in}}}W_{ij}\,x_j$$


整个推导就是下面这一行：

$$  
\|\Delta W\|_{\mathrm{RMS}\to\mathrm{RMS}}  
=\eta\,\|S\|_{\mathrm{RMS}\to\mathrm{RMS}}  
=\eta\sqrt{\frac{d_{\mathrm{in}}}{d_{\mathrm{out}}}}\,\|S\|_2  
=\eta\sqrt{\frac{d_{\mathrm{in}}}{d_{\mathrm{out}}}}\sqrt{d_{\mathrm{out}}d_{\mathrm{in}}}  
=\eta\,d_{\mathrm{in}}  
$$

- 第一个等号在 2.6 证明。
- 第二个等号在 2.5 证明。
- 第三个等号在 2.3 证明。
- 2.1 和 2.2 是准备工作，用来弄清楚 $S$ 的结构。

#### 2.1 单样本 gradient 的每个元素：为什么是 rank 1

Gradient 矩阵的第 $(i,j)$ 个元素是 $\frac{\partial L}{\partial W_{ij}}$，形状和 $W$ 一样。

$L$ 只通过 $y_1,\dots,y_{d_{\mathrm{out}}}$ 依赖 $W$，所以用链式法则：

$$  
\frac{\partial L}{\partial W_{ij}}  
=\sum_{k=1}^{d_{\mathrm{out}}}\frac{\partial L}{\partial y_k}\cdot\frac{\partial y_k}{\partial W_{ij}}  
$$

因为 $y_k=\sum_m W_{km}x_m$ 里只出现 $W$ 第 $k$ 行的元素，所以：

- 如果 $k\neq i$，$y_k$ 里没有 $W_{ij}$，导数是 $0$。
- 如果 $k=i$，$y_i$ 里含 $W_{ij}$ 的那一项是 $W_{ij}x_j$，导数是 $x_j$。

求和里只剩 $k=i$ 这一项：

$$\frac{\partial L}{\partial W_{ij}}=\frac{\partial L}{\partial y_i}\cdot x_j$$

令 $u_i=\frac{\partial L}{\partial y_i}$，$v_j=x_j$，得到：

$$\boxed{(\nabla_WL)_{ij}=u_i\,v_j}$$

把整个矩阵写出来：

$$  
\nabla_WL=  
\begin{pmatrix}  
u_1v_1&u_1v_2&\cdots&u_1v_{d_{\mathrm{in}}}\\  
u_2v_1&u_2v_2&\cdots&u_2v_{d_{\mathrm{in}}}\\  
\vdots&\vdots&&\vdots\\  
u_{d_{\mathrm{out}}}v_1&u_{d_{\mathrm{out}}}v_2&\cdots&u_{d_{\mathrm{out}}}v_{d_{\mathrm{in}}}  
\end{pmatrix}  
=uv^\top  
$$

这种"一列乘一行"叫 outer product（外积）。

第 $i$ 行等于 $u_i$ 乘以同一行 $(v_1,\dots,v_{d_{\mathrm{in}}})$，所以每一行都是同一行的倍数，这就是 rank $=1$。

注意：rank 1 不是因为矩阵只有一行。矩阵仍然是 $d_{\mathrm{out}}\times d_{\mathrm{in}}$，rank 1 来自单样本 gradient 的 outer product 结构。

#### 2.2 取 sign 之后，$S$ 仍然是 outer product

对每个元素取 sign：

$$S_{ij}=\operatorname{sign}(u_iv_j)$$

乘积的 sign 等于 sign 的乘积（正正得正，正负得负，负负得正）：

$$S_{ij}=\operatorname{sign}(u_i)\cdot\operatorname{sign}(v_j)$$

令 $p_i=\operatorname{sign}(u_i)$，$q_j=\operatorname{sign}(v_j)$，得到：

$$\boxed{S_{ij}=p_i\,q_j,\qquad S=pq^\top}$$

所以 $S$ 也是"一列乘一行"，rank 仍然是 1。假设 $u$ 和 $v$ 没有等于 $0$ 的分量，那么 $p$ 和 $q$ 的每个分量都是 $\pm1$。

一般情况下 elementwise sign 可能改变 rank。这里 rank 不变，是因为 gradient 本身是 outer product，上面的推导证明了取 sign 之后还是 outer product。

#### 2.3 计算 $\|S\|_2$

Spectral norm 的定义是：

$$\|S\|_2=\max_{z\neq0}\frac{\|Sz\|_2}{\|z\|_2}$$

这里 $z$ 是任意一个 $d_{\mathrm{in}}$ 维向量。用 $z$ 而不用 $x$，是为了不和这一层的输入混淆。

**(a) 计算 $Sz$。** 它的第 $i$ 个分量是：

$$(Sz)_i=\sum_jS_{ij}z_j=\sum_jp_i\,q_j\,z_j=p_i\Big(\sum_jq_jz_j\Big)$$

括号里是一个数，并且和 $i$ 无关。令 $c=\sum_jq_jz_j$，则 $(Sz)_i=c\,p_i$，也就是：

$$Sz=c\,p$$

无论 $z$ 是什么，$Sz$ 都只是向量 $p$ 乘上一个数。

**(b) 计算 $Sz$ 的长度。** 向量乘一个数，长度乘这个数的绝对值：

$$\|Sz\|_2=|c|\,\|p\|_2$$

**(c) $|c|$ 最大是多少。** $c=\sum_jq_jz_j$ 是 $q$ 和 $z$ 的点积，点积等于两个长度乘以夹角的余弦：

$$c=\|q\|_2\,\|z\|_2\cos\theta$$

因为 $|\cos\theta|\le1$，所以：

$$|c|\le\|q\|_2\,\|z\|_2$$

当 $z$ 和 $q$ 同方向时（比如 $z=q$），等号成立。

**(d) 代回定义。**

$$  
\frac{\|Sz\|_2}{\|z\|_2}  
=\frac{|c|\,\|p\|_2}{\|z\|_2}  
\le\frac{\|q\|_2\,\|z\|_2\,\|p\|_2}{\|z\|_2}  
=\|p\|_2\,\|q\|_2  
$$

这个上限在 $z=q$ 时能取到，所以：

$$\|S\|_2=\|p\|_2\,\|q\|_2$$

**(e) 计算 $\|p\|_2$ 和 $\|q\|_2$。** $p$ 有 $d_{\mathrm{out}}$ 个分量，每个是 $\pm1$，平方都是 $1$：

$$\|p\|_2=\sqrt{\sum_{i=1}^{d_{\mathrm{out}}}p_i^2}=\sqrt{d_{\mathrm{out}}}$$

同理 $\|q\|_2=\sqrt{d_{\mathrm{in}}}$。所以：

$$\boxed{\|S\|_2=\sqrt{d_{\mathrm{out}}\,d_{\mathrm{in}}}}$$

#### 2.4 rank 1 时 spectral norm = Frobenius norm

Frobenius norm 是所有元素平方和开根号。对 $S=pq^\top$：

$$  
\|S\|_F^2  
=\sum_i\sum_jS_{ij}^2  
=\sum_i\sum_jp_i^2\,q_j^2  
=\Big(\sum_ip_i^2\Big)\Big(\sum_jq_j^2\Big)  
=\|p\|_2^2\,\|q\|_2^2  
$$

所以 $\|S\|_F=\|p\|_2\,\|q\|_2$，和 2.3 (d) 得到的 $\|S\|_2$ 相同：

$$\boxed{\|S\|_2=\|S\|_F}$$

这对任何"一列乘一行"的矩阵都成立。它提供了一个更快的算法：$S$ 有 $d_{\mathrm{out}}\times d_{\mathrm{in}}$ 个元素，每个平方都是 $1$，所以

$$\|S\|_F=\sqrt{d_{\mathrm{out}}\,d_{\mathrm{in}}}$$

结果和 2.3 一致。

#### 2.5 换成 RMS-to-RMS norm

一个有 $d$ 个分量的向量 $w$，RMS（Root Mean Square，均方根）定义为：

$$\|w\|_{\mathrm{RMS}}=\sqrt{\frac1d\sum_{i=1}^dw_i^2}=\frac{1}{\sqrt d}\,\|w\|_2$$

RMS-to-RMS norm 的定义和 spectral norm 形式相同，只是把长度换成 RMS：

$$\|S\|_{\mathrm{RMS}\to\mathrm{RMS}}=\max_{z\neq0}\frac{\|Sz\|_{\mathrm{RMS}}}{\|z\|_{\mathrm{RMS}}}$$

分子分母的向量维数不同：

- $z$ 有 $d_{\mathrm{in}}$ 个分量，所以 $\|z\|_{\mathrm{RMS}}=\dfrac{\|z\|_2}{\sqrt{d_{\mathrm{in}}}}$
- $Sz$ 有 $d_{\mathrm{out}}$ 个分量，所以 $\|Sz\|_{\mathrm{RMS}}=\dfrac{\|Sz\|_2}{\sqrt{d_{\mathrm{out}}}}$

代入：

$$  
\frac{\|Sz\|_{\mathrm{RMS}}}{\|z\|_{\mathrm{RMS}}}  
=\frac{\|Sz\|_2/\sqrt{d_{\mathrm{out}}}}{\|z\|_2/\sqrt{d_{\mathrm{in}}}}  
=\sqrt{\frac{d_{\mathrm{in}}}{d_{\mathrm{out}}}}\cdot\frac{\|Sz\|_2}{\|z\|_2}  
$$

前面的系数和 $z$ 无关，可以提到 $\max$ 外面，剩下的正好是 $\|S\|_2$ 的定义：

$$\boxed{\|S\|_{\mathrm{RMS}\to\mathrm{RMS}}=\sqrt{\frac{d_{\mathrm{in}}}{d_{\mathrm{out}}}}\,\|S\|_2}$$

代入 $\|S\|_2=\sqrt{d_{\mathrm{out}}\,d_{\mathrm{in}}}$：

$$  
\|S\|_{\mathrm{RMS}\to\mathrm{RMS}}  
=\sqrt{\frac{d_{\mathrm{in}}}{d_{\mathrm{out}}}}\cdot\sqrt{d_{\mathrm{out}}\,d_{\mathrm{in}}}  
=\sqrt{\frac{d_{\mathrm{in}}\cdot d_{\mathrm{out}}\cdot d_{\mathrm{in}}}{d_{\mathrm{out}}}}  
=\sqrt{d_{\mathrm{in}}^2}  
$$ $$\boxed{\|S\|_{\mathrm{RMS}\to\mathrm{RMS}}=d_{\mathrm{in}}}$$

#### 2.6 乘上 $\eta$

因为 $\Delta W=-\eta S$，所以对任意 $z$ 有 $\Delta W\,z=-\eta\,(Sz)$。

一个向量 $w$ 乘上 $-\eta$ 之后，RMS 变成（用到 $\eta>0$）：

$$\|-\eta\,w\|_{\mathrm{RMS}}=\sqrt{\frac1d\sum_i\eta^2w_i^2}=\eta\,\|w\|_{\mathrm{RMS}}$$

所以对每个 $z$，比值都乘了 $\eta$，最大值也乘 $\eta$：

$$  
\|\Delta W\|_{\mathrm{RMS}\to\mathrm{RMS}}  
=\max_{z\neq0}\frac{\|-\eta\,Sz\|_{\mathrm{RMS}}}{\|z\|_{\mathrm{RMS}}}  
=\eta\max_{z\neq0}\frac{\|Sz\|_{\mathrm{RMS}}}{\|z\|_{\mathrm{RMS}}}  
=\eta\,\|S\|_{\mathrm{RMS}\to\mathrm{RMS}}  
$$

这就是 norm 的 homogeneous property：$\|cA\|=|c|\,\|A\|$。代入 2.5 的结果：

$$\boxed{\|\Delta W\|_{\mathrm{RMS}\to\mathrm{RMS}}=\eta\,d_{\mathrm{in}}}$$

这是整个推导最重要的结果：即使 $\eta$ 完全不变，只要 $d_{\mathrm{in}}$ 改变，更新的实际大小也会改变。

#### 2.7 结论：$\eta\propto 1/d_{\mathrm{in}}$

要求更新大小不超过 $\gamma$：

$$  
\|\Delta W\|_{\mathrm{RMS}\to\mathrm{RMS}}\le\gamma  
\quad\Longleftrightarrow\quad  
\eta\,d_{\mathrm{in}}\le\gamma  
\quad\Longleftrightarrow\quad  
\boxed{\eta\le\frac{\gamma}{d_{\mathrm{in}}}}  
$$

从 scaling 角度：

$$\boxed{\eta\propto\frac{1}{d_{\mathrm{in}}}}$$

使用时注意三点：

- $d_{\mathrm{in}}$ 由网络结构决定，训练中不变。所以 $\frac{\gamma}{d_{\mathrm{in}}}$ 是训练开始前就定好的固定值，从第一步起每一步都用它：

$$W_{t+1}=W_t-\frac{\gamma}{d_{\mathrm{in}}}\,\operatorname{sign}(\nabla_WL)$$

- 每一层的 $d_{\mathrm{in}}$ 不同，所以每一层的 learning rate 不同。$\gamma$ 对所有层相同，是真正要调的超参数。
- 这样设置之后，每一层每一步的实际更新大小都是 $\frac{\gamma}{d_{\mathrm{in}}}\cdot d_{\mathrm{in}}=\gamma$，和层的宽度无关。

这就是用 SignSGD / Adam 举例说明的 $\mu$P essence。
---

## 3. $\mu$P 到底想控制什么？Feature Learning 的两个目标

重新把问题拉回 feature learning。

一层 hidden feature 记为：

$$
h_l.
$$

忽略 bias 和 nonlinearity 时：

$$
\boxed{
h_l=W_lh_{l-1}
}
$$

课件提出两个 desiderata：

$$
\boxed{
\|h_l\|_{\mathrm{RMS}}=\Theta(1)
}
$$

以及

$$
\boxed{
\|\Delta h_l\|_{\mathrm{RMS}}=\Theta(1)
}
$$

第一条：网络变宽时，feature 本身不要爆炸或消失。

第二条：网络变宽时，一次训练造成的 feature change 也不要爆炸或消失；否则宽网络可能越来越“学不动 feature”。

所以可以粗略理解为：

$$
\boxed{
\text{Xavier：主要关心 forward scale}
}
$$

$$
\boxed{
\mu P：forward scale + training update scale 都要稳定
}
$$

---

## 4. 最后几页：老师的方法 vs 另一种 induced-norm 方法

这部分最容易混乱，因为两种讲法的目标相同，但证明路径不同。

### 4.1 目标 A：为什么希望 $\|W_l\|_{\mathrm{RMS}\to\mathrm{RMS}}=\Theta(1)$？

#### 老师在 p.26 的方法：用 top singular-vector alignment 得到等号

先由：

$$
\|h\|_{\mathrm{RMS}}
=
\frac{\|h\|_2}{\sqrt d}
$$

如果：

$$
\|h_{l-1}\|_{\mathrm{RMS}}=\Theta(1),
$$

且

$$
h_{l-1}\in\mathbb R^{d_{\mathrm{in}}},
$$

那么：

$$
\boxed{
\|h_{l-1}\|_2
=
\Theta(\sqrt{d_{\mathrm{in}}})
}
$$

同理，若：

$$
\|h_l\|_{\mathrm{RMS}}=\Theta(1),
$$

则：

$$
\boxed{
\|h_l\|_2
=
\Theta(\sqrt{d_{\mathrm{out}}})
}
$$

课件再加一个关键条件：

> $h_{l-1}$ 与 $W_l$ 的 top singular vector 对齐（课件写 “can show this is the case”）。

这样：

$$
\boxed{
\|W_lh_{l-1}\|_2
=
\|W_l\|_2
\|h_{l-1}\|_2
}
$$

因为：

$$
h_l=W_lh_{l-1},
$$

所以：

$$
\Theta(\sqrt{d_{\mathrm{out}}})
=
\|W_l\|_2
\Theta(\sqrt{d_{\mathrm{in}}}).
$$

因此：

$$
\boxed{
\|W_l\|_2
=
\Theta\left(
\sqrt{\frac{d_{\mathrm{out}}}{d_{\mathrm{in}}}}
\right)
}
$$

再利用：

$$
\|W_l\|_{\mathrm{RMS}\to\mathrm{RMS}}
=
\sqrt{\frac{d_{\mathrm{in}}}{d_{\mathrm{out}}}}
\|W_l\|_2,
$$

得到：

$$
\boxed{
\|W_l\|_{\mathrm{RMS}\to\mathrm{RMS}}
=
\Theta(1)
}
$$

这就是老师的证明路径：

$$
\text{feature RMS }\Theta(1)
\Rightarrow
\text{feature L2 scale}
\Rightarrow
\text{top-singular alignment}
\Rightarrow
\|W_l\|_2\text{ scaling}
\Rightarrow
\|W_l\|_{\mathrm{RMS}\to\mathrm{RMS}}=\Theta(1).
$$

#### 另一种更直观但更弱的方法：直接用 induced norm upper bound

RMS-to-RMS norm 的定义直接给：

$$
\boxed{
\|W_lh_{l-1}\|_{\mathrm{RMS}}
\le
\|W_l\|_{\mathrm{RMS}\to\mathrm{RMS}}
\|h_{l-1}\|_{\mathrm{RMS}}
}
$$

如果：

$$
\|W_l\|_{\mathrm{RMS}\to\mathrm{RMS}}=\Theta(1)
$$

和

$$
\|h_{l-1}\|_{\mathrm{RMS}}=\Theta(1),
$$

那么只能得到：

$$
\|h_l\|_{\mathrm{RMS}}=O(1).
$$

也就是可以保证“不爆炸”，但光靠这个 upper bound 不能证明它一定不会趋近于 0。

所以：

- 老师的方法更强，因为加入 top singular-vector alignment 后可以用等号做 scaling 推导；
- induced-norm 方法更直观，但严格来说主要给 upper bound。

---

### 4.2 目标 B：为什么还要 $\|\Delta W_l\|_{\mathrm{RMS}\to\mathrm{RMS}}=\Theta(1)$？

Lecture 8 p.27 提出第二个 condition：

$$
\boxed{
\|\Delta W_l\|_{\mathrm{RMS}\to\mathrm{RMS}}
=
\Theta(1)
}
$$

利用 RMS-to-RMS 和 spectral norm 的关系：

$$
\|\Delta W_l\|_{\mathrm{RMS}\to\mathrm{RMS}}
=
\sqrt{\frac{d_{\mathrm{in}}}{d_{\mathrm{out}}}}
\|\Delta W_l\|_2,
$$

所以等价于：

$$
\boxed{
\|\Delta W_l\|_2
=
\Theta\left(
\sqrt{\frac{d_{\mathrm{out}}}{d_{\mathrm{in}}}}
\right)
}
$$

这和 $W_l$ 本身的 spectral-norm scaling 是同一个量级。

---

### 4.3 老师课件中的 $\Delta h_l$ 公式

课件写：

$$
\boxed{
\Delta h_l
=
\Delta W_lh_{l-1}
+
W_l\Delta h_{l-1}
}
$$

这应该理解为 **first-order / differential view**。

它的两项分别是：

$$
\Delta W_lh_{l-1}
$$

当前这一层 weight update 对 feature 的直接作用；

以及：

$$
W_l\Delta h_{l-1}
$$

上一层 feature change 经过当前 $W_l$ 向后传播。

对 L2 norm 用 triangle inequality：

$$
\|a+b\|_2
\le
\|a\|_2+\|b\|_2,
$$

得到：

$$
\|\Delta h_l\|_2
\le
\|\Delta W_lh_{l-1}\|_2
+
\|W_l\Delta h_{l-1}\|_2.
$$

再用 spectral norm 的 induced property：

$$
\|Ax\|_2
\le
\|A\|_2\|x\|_2,
$$

所以：

$$
\boxed{
\|\Delta h_l\|_2
\le
\|\Delta W_l\|_2\|h_{l-1}\|_2
+
\|W_l\|_2\|\Delta h_{l-1}\|_2
}
$$

假设上一层已经满足 feature-learning scaling：

$$
\|h_{l-1}\|_2
=
\Theta(\sqrt{d_{\mathrm{in}}}),
$$

$$
\|\Delta h_{l-1}\|_2
=
\Theta(\sqrt{d_{\mathrm{in}}}),
$$

并且：

$$
\|W_l\|_2,
\|\Delta W_l\|_2
=
\Theta\left(
\sqrt{\frac{d_{\mathrm{out}}}{d_{\mathrm{in}}}}
\right),
$$

那么右边每一项都是：

$$
\Theta\left(
\sqrt{\frac{d_{\mathrm{out}}}{d_{\mathrm{in}}}}
\right)
\Theta(\sqrt{d_{\mathrm{in}}})
=
\Theta(\sqrt{d_{\mathrm{out}}}).
$$

因此由这个 upper bound 至少严格得到：

$$
\boxed{
\|\Delta h_l\|_2
=
O(\sqrt{d_{\mathrm{out}}})
}
$$

也就是：

$$
\boxed{
\|\Delta h_l\|_{\mathrm{RMS}}
=
O(1)
}
$$

课件的目标是更强的：

$$
\|\Delta h_l\|_{\mathrm{RMS}}=\Theta(1).
$$

从上面这些 inequality 本身主要能控制“不爆炸”；要得到严格 lower bound / non-vanishing，还需要额外结构或不发生严重 cancellation 的假设。

---

### 4.4 如果不用 first-order approximation，精确展开是什么？

这是课件没有展开、但为了避免混淆必须记住的补充。

原来：

$$
h_l=W_lh_{l-1}.
$$

训练后：

$$
W_l\to W_l+\Delta W_l,
$$

$$
h_{l-1}\to h_{l-1}+\Delta h_{l-1}.
$$

所以精确地：

$$
h_l+\Delta h_l
=
(W_l+\Delta W_l)
(h_{l-1}+\Delta h_{l-1}).
$$

展开：

$$
h_l+\Delta h_l
=
W_lh_{l-1}
+
\Delta W_lh_{l-1}
+
W_l\Delta h_{l-1}
+
\Delta W_l\Delta h_{l-1}.
$$

减掉：

$$
h_l=W_lh_{l-1},
$$

得到精确式：

$$
\boxed{
\Delta h_l
=
\Delta W_lh_{l-1}
+
W_l\Delta h_{l-1}
+
\Delta W_l\Delta h_{l-1}
}
$$

最后一个：

$$
\Delta W_l\Delta h_{l-1}
$$

是二阶 cross term。

如果采用 small-update / first-order approximation，就忽略它：

$$
\boxed{
\Delta h_l
\approx
\Delta W_lh_{l-1}
+
W_l\Delta h_{l-1}
}
$$

这和 Lecture 7 一开始 local linearization 的思想完全一致：只保留一阶变化，忽略二阶小量。

因此：

- **老师课件**：直接使用 first-order 两项形式；
- **精确有限差分展开**：会多出 $\Delta W_l\Delta h_{l-1}$；
- 两者并不矛盾，区别在于是否忽略二阶项。

---

## 5. 把 Lecture 8 的 $\mu$P 逻辑完整串起来

最重要的不是单独背公式，而是能说出下面这条主线：

网络变宽时，我们希望：

$$
\boxed{
\|h_l\|_{\mathrm{RMS}}=\Theta(1)
}
$$

也希望：

$$
\boxed{
\|\Delta h_l\|_{\mathrm{RMS}}=\Theta(1)
}
$$

于是希望 matrix 本身和 matrix update 都有稳定的 effective scale：

$$
\boxed{
\|W_l\|_{\mathrm{RMS}\to\mathrm{RMS}}=\Theta(1)
}
$$

$$
\boxed{
\|\Delta W_l\|_{\mathrm{RMS}\to\mathrm{RMS}}=\Theta(1)
}
$$

对于 Lecture 8 分析的 SignSGD / Adam 简化情形：

$$
\|\Delta W_l\|_{\mathrm{RMS}\to\mathrm{RMS}}
=
\eta d_{\mathrm{in}}.
$$

为了让它保持 constant order：

$$
\eta d_{\mathrm{in}}=\Theta(1),
$$

所以：

$$
\boxed{
\eta
=
\Theta\left(\frac1{d_{\mathrm{in}}}\right)
}
$$

这就是 Lecture 8 最具体地展示的 $\mu$P scaling rule。

---

## 6. 考试 / 复习时建议掌握的层级

### 必须真正理解

1. $\mu$P 的目的：网络 width 改变时，feature 和 feature update 的 scale 不要被 width 搞乱。
2. 两个 desiderata：

$$
\|h_l\|_{\mathrm{RMS}}=\Theta(1),
\qquad
\|\Delta h_l\|_{\mathrm{RMS}}=\Theta(1).
$$

3. 为什么希望：

$$
\|W_l\|_{\mathrm{RMS}\to\mathrm{RMS}}=\Theta(1),
\qquad
\|\Delta W_l\|_{\mathrm{RMS}\to\mathrm{RMS}}=\Theta(1).
$$

4. SignSGD / Adam 简化分析的主推导：

$$
\boxed{
\|\Delta W\|_{\mathrm{RMS}\to\mathrm{RMS}}
=
\eta d_{\mathrm{in}}
}
$$

$$
\boxed{
\eta\propto\frac1{d_{\mathrm{in}}}
}
$$

### 最好能自己重新推出来

- rank 1 gradient 为什么能写成 $uv^\top$；
- 为什么 sign 后仍 rank 1；
- rank 1 时为什么 spectral norm = Frobenius norm；
- 为什么 $\|S\|_F=\sqrt{d_{\mathrm{out}}d_{\mathrm{in}}}$；
- RMS-to-RMS 与 spectral norm 的换算；
- p.26 老师从 feature RMS 反推出 $\|W_l\|_2$ scaling 的过程。

### 不需要死记

- 每一个中间 trace identity；
- 每一个 $\Theta/O$ 的形式化定义证明；
- 只要能在需要时从定义重新构造即可。

---

## 7. 一句话总结

$$
\boxed{
\mu P
\text{ 的核心不是“某个固定 learning rate 公式”，而是规定 width 改变时各个量如何缩放，使 network 的 forward scale 和 learning dynamics 都保持稳定。}
}
$$

Lecture 8 中最具体的例子就是：

$$
\boxed{
\text{SignSGD / Adam simplified analysis:}
\qquad
\eta\propto\frac1{d_{\mathrm{in}}}
}
$$

以维持：

$$
\boxed{
\|\Delta W\|_{\mathrm{RMS}\to\mathrm{RMS}}=\Theta(1)
}
$$
