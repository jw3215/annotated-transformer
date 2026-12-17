# -*- coding: utf-8 -*-
# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown] id="SX7UC-8jTsp7"
#
# <center><h1>The Annotated Transformer</h1> </center>
#
#
# <center>
# <p><a href="https://arxiv.org/abs/1706.03762">Attention is All You Need
# </a></p>
# </center>
#
# <img src="images/aiayn.png" width="70%"/>
#
# * *v2022: Austin Huang, Suraj Subramanian, Jonathan Sum, Khalid Almubarak,
#    and Stella Biderman.*
# * *[원본](https://nlp.seas.harvard.edu/2018/04/03/attention.html):
#    [Sasha Rush](http://rush-nlp.com/).*
#
#
# 트랜스포머는 지난 <s>1년</s> 5년 동안 많은 사람들의 관심을 받아 왔다. 이 글은
# 해당 논문을 한 줄씩 구현하는 형태로 주석을 단 버전을 제시한다. 원 논문의 일부
# 절을 재배치하거나 삭제하고, 전반에 걸쳐 주석을 추가했다. 이 문서 자체가
# 동작하는 노트북이며, 그대로 사용할 수 있는 완전한 구현이기도 하다. 코드는
# [여기](https://github.com/harvardnlp/annotated-transformer/)에서 확인할 수
# 있다.
#


# %% [markdown] id="RSntDwKhTsp-"
# <h3> 목차 </h3>
# <ul>
# <li><a href="#prelims">사전 준비</a></li>
# <li><a href="#background">배경</a></li>
# <li><a href="#part-1-model-architecture">파트 1: 모델 아키텍처</a></li>
# <li><a href="#model-architecture">모델 아키텍처</a><ul>
# <li><a href="#encoder-and-decoder-stacks">인코더와 디코더 스택</a></li>
# <li><a href="#position-wise-feed-forward-networks">위치별 피드포워드
# 네트워크</a></li>
# <li><a href="#embeddings-and-softmax">임베딩과 Softmax</a></li>
# <li><a href="#positional-encoding">위치 인코딩</a></li>
# <li><a href="#full-model">전체 모델</a></li>
# <li><a href="#inference">추론:</a></li>
# </ul></li>
# <li><a href="#part-2-model-training">파트 2: 모델 학습</a></li>
# <li><a href="#training">학습</a><ul>
# <li><a href="#batches-and-masking">배치와 마스킹</a></li>
# <li><a href="#training-loop">학습 루프</a></li>
# <li><a href="#training-data-and-batching">학습 데이터와 배칭</a></li>
# <li><a href="#hardware-and-schedule">하드웨어와 학습 일정</a></li>
# <li><a href="#optimizer">옵티마이저</a></li>
# <li><a href="#regularization">규제(Regularization)</a></li>
# </ul></li>
# <li><a href="#a-first-example">첫 번째 예제</a><ul>
# <li><a href="#synthetic-data">합성 데이터</a></li>
# <li><a href="#loss-computation">손실 계산</a></li>
# <li><a href="#greedy-decoding">그리디 디코딩</a></li>
# </ul></li>
# <li><a href="#part-3-a-real-world-example">파트 3: 실제 예제</a>
# <ul>
# <li><a href="#data-loading">데이터 로딩</a></li>
# <li><a href="#iterators">이터레이터</a></li>
# <li><a href="#training-the-system">시스템 학습</a></li>
# </ul></li>
# <li><a href="#additional-components-bpe-search-averaging">추가
# 구성 요소: BPE, 탐색, 평균화</a></li>
# <li><a href="#results">결과</a><ul>
# <li><a href="#attention-visualization">어텐션 시각화</a></li>
# <li><a href="#encoder-self-attention">인코더 셀프 어텐션</a></li>
# <li><a href="#decoder-self-attention">디코더 셀프 어텐션</a></li>
# <li><a href="#decoder-src-attention">디코더 소스 어텐션</a></li>
# </ul></li>
# <li><a href="#conclusion">결론</a></li>
# </ul>


# %% [markdown] id="BhmOhn9lTsp8"
# <a id="prelims"></a>
#
# # 사전 준비
#
# <a href="#background">건너뛰기</a>

# %% id="NwClcbH6Tsp8"
# # !pip install -r requirements.txt

# %% id="NwClcbH6Tsp8"
# # Uncomment for colab
# #
# # !pip install -q torchdata==0.3.0 torchtext==0.12 spacy==3.2 altair GPUtil
# # !python -m spacy download de_core_news_sm
# # !python -m spacy download en_core_web_sm


# %% id="v1-1MX6oTsp9"
import os
from os.path import exists
import torch
import torch.nn as nn
from torch.nn.functional import log_softmax, pad
import math
import copy
import time
from torch.optim.lr_scheduler import LambdaLR
import pandas as pd
import altair as alt
from torchtext.data.functional import to_map_style_dataset
from torch.utils.data import DataLoader
from torchtext.vocab import build_vocab_from_iterator
import torchtext.datasets as datasets
import spacy
import GPUtil
import warnings
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP


# Set to False to skip notebook execution (e.g. for debugging)
warnings.filterwarnings("ignore")
RUN_EXAMPLES = True


# %%
# Some convenience helper functions used throughout the notebook


def get_device(gpu=0):
    "Pick the best available device: CUDA > MPS (Apple Silicon) > CPU."
    if torch.cuda.is_available():
        return torch.device(f"cuda:{gpu}")
    if (
        getattr(torch.backends, "mps", None)
        and torch.backends.mps.is_available()
    ):
        return torch.device("mps")
    return torch.device("cpu")


def is_interactive_notebook():
    return __name__ == "__main__"


def show_example(fn, args=[]):
    if __name__ == "__main__" and RUN_EXAMPLES:
        return fn(*args)


def execute_example(fn, args=[]):
    if __name__ == "__main__" and RUN_EXAMPLES:
        fn(*args)


class DummyOptimizer(torch.optim.Optimizer):
    def __init__(self):
        self.param_groups = [{"lr": 0}]
        None

    def step(self):
        None

    def zero_grad(self, set_to_none=False):
        None


class DummyScheduler:
    def step(self):
        None


# %% [markdown] id="jx49WRyfTsp-"
# > 내 설명은 블록 인용으로 표시한다. 본문은 모두 논문 자체에서 가져온 것이다.

# %% [markdown] id="7phVeWghTsp_"
# <a id="background"></a>
#
# # 배경
#

# %% [markdown] id="83ZDS91dTsqA"
#
# 순차적 계산을 줄이려는 목표는 Extended Neural GPU, ByteNet, ConvS2S의
# 기반이기도 한데, 이들은 모두 컨볼루션 신경망을 기본 구성 요소로 사용하여 모든
# 입력과 출력 위치에 대한 은닉 표현을 병렬로 계산한다. 이러한 모델에서는 임의의
# 두 입력 또는 출력 위치의 신호를 연관시키는 데 필요한 연산의 수가 위치 사이의
# 거리에 따라 증가하는데, ConvS2S에서는 선형적으로, ByteNet에서는 로그적으로
# 증가한다. 이로 인해 멀리 떨어진 위치 사이의 의존성을 학습하기가 더
# 어려워진다. 트랜스포머에서는 이것이 상수 개수의 연산으로 줄어들지만, 어텐션
# 가중치가 적용된 위치들을 평균하기 때문에 유효 해상도가 감소하는 대가를
# 치른다. 이 효과는 멀티 헤드 어텐션으로 상쇄한다.
#
# 셀프 어텐션은 때때로 인트라 어텐션(intra-attention)이라고도 불리며, 시퀀스의
# 표현을 계산하기 위해 단일 시퀀스 내의 서로 다른 위치들을 연관시키는 어텐션
# 메커니즘이다. 셀프 어텐션은 독해, 생성 요약, 텍스트 함의, 과제 독립적 문장
# 표현 학습 등 다양한 과제에서 성공적으로 사용되어 왔다. 종단 간(end-to-end)
# 메모리 네트워크는 시퀀스 정렬 순환 대신 순환적 어텐션 메커니즘에 기반하며,
# 단순 언어 질의응답 및 언어 모델링 과제에서 좋은 성능을 보이는 것으로
# 나타났다.
#
# 그러나 우리가 아는 한, 트랜스포머는 시퀀스 정렬 RNN이나 컨볼루션을 사용하지
# 않고 입력과 출력의 표현을 계산하기 위해 전적으로 셀프 어텐션에만 의존하는
# 최초의 변환(transduction) 모델이다.

# %% [markdown]
# <a id="part-1-model-architecture"></a>
#
# # 파트 1: 모델 아키텍처
#

# %% [markdown] id="pFrPajezTsqB"
# <a id="model-architecture"></a>
#
# # 모델 아키텍처
#

# %% [markdown] id="ReuU_h-fTsqB"
#
# 경쟁력 있는 신경망 시퀀스 변환 모델 대부분은 인코더-디코더 구조를 가진다
# [(cite)](https://arxiv.org/abs/1409.0473). 여기서 인코더는 기호 표현의 입력
# 시퀀스 $(x_1, ..., x_n)$를 연속 표현의 시퀀스
# $\mathbf{z} = (z_1, ..., z_n)$로 매핑한다. $\mathbf{z}$가 주어지면, 디코더는
# 기호로 이루어진 출력 시퀀스 $(y_1,...,y_m)$를 한 번에 하나의 원소씩 생성한다.
# 각 단계에서 모델은 자기회귀적(auto-regressive)이며
# [(cite)](https://arxiv.org/abs/1308.0850), 다음 기호를 생성할 때 이전에
# 생성된 기호들을 추가 입력으로 사용한다.

# %% id="k0XGXhzRTsqB"
class EncoderDecoder(nn.Module):
    """
    A standard Encoder-Decoder architecture. Base for this and many
    other models.
    """

    def __init__(self, encoder, decoder, src_embed, tgt_embed, generator):
        super(EncoderDecoder, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.generator = generator

    def forward(self, src, tgt, src_mask, tgt_mask):
        "Take in and process masked src and target sequences."
        return self.decode(self.encode(src, src_mask), src_mask, tgt, tgt_mask)

    def encode(self, src, src_mask):
        return self.encoder(self.src_embed(src), src_mask)

    def decode(self, memory, src_mask, tgt, tgt_mask):
        return self.decoder(self.tgt_embed(tgt), memory, src_mask, tgt_mask)


# %% id="NKGoH2RsTsqC"
class Generator(nn.Module):
    "Define standard linear + softmax generation step."

    def __init__(self, d_model, vocab):
        super(Generator, self).__init__()
        self.proj = nn.Linear(d_model, vocab)

    def forward(self, x):
        return log_softmax(self.proj(x), dim=-1)


# %% [markdown] id="mOoEnF_jTsqC"
#
# 트랜스포머는 인코더와 디코더 양쪽 모두에 대해 쌓아 올린 셀프 어텐션과
# 점별(point-wise) 완전 연결 레이어를 사용하는 이 전체 아키텍처를 따르며,
# 각각 그림 1의 왼쪽 절반과 오른쪽 절반에 나타나 있다.

# %% [markdown] id="oredWloYTsqC"
# ![](images/ModalNet-21.png)


# %% [markdown] id="bh092NZBTsqD"
# <a id="encoder-and-decoder-stacks"></a>
#
# ## 인코더와 디코더 스택
#
# <a id="encoder"></a>
#
# ### 인코더
#
# 인코더는 $N=6$개의 동일한 레이어를 쌓아 구성된다.

# %% id="2gxTApUYTsqD"
def clones(module, N):
    "Produce N identical layers."
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


# %% id="xqVTz9MkTsqD"
class Encoder(nn.Module):
    "Core encoder is a stack of N layers"

    def __init__(self, layer, N):
        super(Encoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)

    def forward(self, x, mask):
        "Pass the input (and mask) through each layer in turn."
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


# %% [markdown] id="GjAKgjGwTsqD"
#
# 두 서브 레이어 각각의 주위에 잔차 연결
# [(cite)](https://arxiv.org/abs/1512.03385)을 적용하고, 그 뒤에 레이어 정규화
# [(cite)](https://arxiv.org/abs/1607.06450)를 수행한다.

# %% id="3jKa_prZTsqE"
class LayerNorm(nn.Module):
    "Construct a layernorm module (See citation for details)."

    def __init__(self, features, eps=1e-6):
        super(LayerNorm, self).__init__()
        self.a_2 = nn.Parameter(torch.ones(features))
        self.b_2 = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2


# %% [markdown] id="nXSJ3QYmTsqE"
#
# 즉, 각 서브 레이어의 출력은 $\mathrm{LayerNorm}(x +
# \mathrm{Sublayer}(x))$이며, 여기서 $\mathrm{Sublayer}(x)$는 서브 레이어
# 자체가 구현하는 함수이다. 각 서브 레이어의 출력에는 드롭아웃
# [(cite)](http://jmlr.org/papers/v15/srivastava14a.html)을 적용하며, 이는
# 서브 레이어 입력에 더해져 정규화되기 전에 이루어진다.
#
# 이러한 잔차 연결을 용이하게 하기 위해, 모델 내의 모든 서브 레이어와
# 임베딩 레이어는 차원 $d_{\text{model}}=512$의 출력을 생성한다.

# %% id="U1P7zI0eTsqE"
class SublayerConnection(nn.Module):
    """
    A residual connection followed by a layer norm.
    Note for code simplicity the norm is first as opposed to last.
    """

    def __init__(self, size, dropout):
        super(SublayerConnection, self).__init__()
        self.norm = LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        "Apply residual connection to any sublayer with the same size."
        return x + self.dropout(sublayer(self.norm(x)))


# %% [markdown] id="ML6oDlEqTsqE"
#
# 각 레이어는 두 개의 서브 레이어로 이루어진다. 첫 번째는 멀티 헤드 셀프 어텐션
# 메커니즘이고, 두 번째는 단순한 위치별(position-wise) 완전 연결 피드포워드
# 네트워크이다.

# %% id="qYkUFr6GTsqE"
class EncoderLayer(nn.Module):
    "Encoder is made up of self-attn and feed forward (defined below)"

    def __init__(self, size, self_attn, feed_forward, dropout):
        super(EncoderLayer, self).__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 2)
        self.size = size

    def forward(self, x, mask):
        "Follow Figure 1 (left) for connections."
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))
        return self.sublayer[1](x, self.feed_forward)


# %% [markdown] id="7ecOQIhkTsqF"
# <a id="decoder"></a>
#
# ### 디코더
#
# 디코더 역시 $N=6$개의 동일한 레이어를 쌓아 구성된다.
#

# %%
class Decoder(nn.Module):
    "Generic N layer decoder with masking."

    def __init__(self, layer, N):
        super(Decoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)

    def forward(self, x, memory, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.norm(x)


# %% [markdown] id="dXlCB12pTsqF"
#
# 각 인코더 레이어의 두 서브 레이어에 더하여, 디코더는 세 번째 서브 레이어를
# 삽입하는데, 이 서브 레이어는 인코더 스택의 출력에 대해 멀티 헤드 어텐션을
# 수행한다. 인코더와 마찬가지로, 각 서브 레이어의 주위에 잔차 연결을 적용하고
# 그 뒤에 레이어 정규화를 수행한다.

# %% id="M2hA1xFQTsqF"
class DecoderLayer(nn.Module):
    "Decoder is made of self-attn, src-attn, and feed forward (defined below)"

    def __init__(self, size, self_attn, src_attn, feed_forward, dropout):
        super(DecoderLayer, self).__init__()
        self.size = size
        self.self_attn = self_attn
        self.src_attn = src_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 3)

    def forward(self, x, memory, src_mask, tgt_mask):
        "Follow Figure 1 (right) for connections."
        m = memory
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, tgt_mask))
        x = self.sublayer[1](x, lambda x: self.src_attn(x, m, m, src_mask))
        return self.sublayer[2](x, self.feed_forward)


# %% [markdown] id="FZz5rLl4TsqF"
#
# 또한 디코더 스택의 셀프 어텐션 서브 레이어를 수정하여 어떤 위치가 그 이후의
# 위치들에 주목하지 못하도록 한다. 이 마스킹은 출력 임베딩이 한 위치만큼 어긋나
# 있다는 사실과 결합되어, 위치 $i$에 대한 예측이 $i$보다 작은 위치의 알려진
# 출력에만 의존할 수 있도록 보장한다.

# %% id="QN98O2l3TsqF"
def subsequent_mask(size):
    "Mask out subsequent positions."
    attn_shape = (1, size, size)
    subsequent_mask = torch.triu(torch.ones(attn_shape), diagonal=1).type(
        torch.uint8
    )
    return subsequent_mask == 0


# %% [markdown] id="Vg_f_w-PTsqG"
#
# > 아래 어텐션 마스크는 각 타깃 단어(행)가 참조할 수 있도록 허용된 위치(열)를
# > 보여준다. 학습 중에는 단어가 미래의 단어에 주목하는 것이 차단된다.

# %% id="ht_FtgYAokC4"
def example_mask():
    LS_data = pd.concat(
        [
            pd.DataFrame(
                {
                    "Subsequent Mask": subsequent_mask(20)[0][x, y].flatten(),
                    "Window": y,
                    "Masking": x,
                }
            )
            for y in range(20)
            for x in range(20)
        ]
    )

    return (
        alt.Chart(LS_data)
        .mark_rect()
        .properties(height=250, width=250)
        .encode(
            alt.X("Window:O"),
            alt.Y("Masking:O"),
            alt.Color("Subsequent Mask:Q", scale=alt.Scale(scheme="viridis")),
        )
        .interactive()
    )


show_example(example_mask)

# %% [markdown] id="Qto_yg7BTsqG"
# <a id="attention"></a>
#
# ### 어텐션
#
# 어텐션 함수는 쿼리와 키-값 쌍의 집합을 출력으로 매핑하는 것으로 설명할 수
# 있으며, 여기서 쿼리, 키, 값, 출력은 모두 벡터이다. 출력은 값들의 가중 합으로
# 계산되며, 각 값에 할당되는 가중치는 쿼리와 그에 대응하는 키의 호환성
# 함수(compatibility function)로 계산된다.
#
# 여기서 사용하는 어텐션을 "스케일드 내적 어텐션(Scaled Dot-Product
# Attention)"이라고 부른다. 입력은 차원 $d_k$의 쿼리와 키, 그리고 차원 $d_v$의
# 값으로 구성된다. 쿼리와 모든 키의 내적을 계산하고, 각각을 $\sqrt{d_k}$로 나눈
# 뒤, softmax 함수를 적용하여 값에 대한 가중치를 얻는다.
#
#
#
# ![](images/ModalNet-19.png)


# %% [markdown] id="EYJLWk6cTsqG"
#
# 실제로는 한 집합의 쿼리들에 대해 어텐션 함수를 동시에 계산하며, 이 쿼리들은
# 행렬 $Q$로 묶어 둔다. 키와 값 또한 각각 행렬 $K$와 $V$로 묶는다. 출력 행렬은
# 다음과 같이 계산한다:
#
# $$
#    \mathrm{Attention}(Q, K, V) = \mathrm{softmax}(\frac{QK^T}{\sqrt{d_k}})V
# $$

# %% id="qsoVxS5yTsqG"
def attention(query, key, value, mask=None, dropout=None):
    "Compute 'Scaled Dot Product Attention'"
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    p_attn = scores.softmax(dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    return torch.matmul(p_attn, value), p_attn


# %% [markdown] id="jUkpwu8kTsqG"
#
# 가장 흔히 사용되는 두 가지 어텐션 함수는 덧셈 어텐션(additive
# attention) [(cite)](https://arxiv.org/abs/1409.0473)과 내적(곱셈)
# 어텐션(dot-product attention)이다. 내적 어텐션은 $\frac{1}{\sqrt{d_k}}$의
# 스케일링 인자를 제외하면 우리의 알고리즘과 동일하다. 덧셈 어텐션은 하나의
# 은닉층을 가진 피드포워드 네트워크를 사용하여 호환성 함수를 계산한다. 이
# 둘은 이론적 복잡도 면에서는 비슷하지만, 내적 어텐션은 고도로 최적화된
# 행렬 곱셈 코드를 사용하여 구현할 수 있기 때문에 실제로는 훨씬 빠르고
# 공간 효율적이다.
#
#
# $d_k$ 값이 작을 때는 두 메커니즘의 성능이 비슷하지만, $d_k$ 값이 커지면
# 스케일링하지 않은 내적 어텐션보다 덧셈 어텐션의 성능이 더 우수하다
# [(cite)](https://arxiv.org/abs/1703.03906). 우리는 $d_k$ 값이 클 경우 내적의
# 크기가 커져 softmax 함수를 그래디언트가 극도로 작아지는 영역으로 밀어 넣기
# 때문이라고 추측한다(내적이 왜 커지는지 설명하자면, $q$와 $k$의 각 성분이 평균
# $0$, 분산 $1$인 독립 확률 변수라고 가정하자. 그러면 그 내적
# $q \cdot k = \sum_{i=1}^{d_k} q_ik_i$은 평균 $0$, 분산 $d_k$를 가진다). 이
# 효과를 상쇄하기 위해 내적을 $\frac{1}{\sqrt{d_k}}$로 스케일링한다.
#
#

# %% [markdown] id="bS1FszhVTsqG"
# ![](images/ModalNet-20.png)


# %% [markdown] id="TNtVyZ-pTsqH"
#
# 멀티 헤드 어텐션은 모델이 서로 다른 위치에 있는 서로 다른 표현
# 부분공간(representation subspace)의 정보에 동시에 주목할 수 있게 해 준다.
# 단일 어텐션 헤드만 사용하면 평균화로 인해 이것이 억제된다.
#
# $$
# \mathrm{MultiHead}(Q, K, V) =
#     \mathrm{Concat}(\mathrm{head_1}, ..., \mathrm{head_h})W^O \\
#     \text{where}~\mathrm{head_i} = \mathrm{Attention}(QW^Q_i, KW^K_i, VW^V_i)
# $$
#
# 여기서 사영(projection)은 파라미터 행렬 $W^Q_i \in
# \mathbb{R}^{d_{\text{model}} \times d_k}$, $W^K_i \in
# \mathbb{R}^{d_{\text{model}} \times d_k}$, $W^V_i \in
# \mathbb{R}^{d_{\text{model}} \times d_v}$, 그리고 $W^O \in
# \mathbb{R}^{hd_v \times d_{\text{model}}}$이다.
#
# 이 연구에서는 $h=8$개의 병렬 어텐션 레이어, 즉 헤드를 사용한다. 각 헤드에
# 대해 $d_k=d_v=d_{\text{model}}/h=64$를 사용한다. 각 헤드의 차원이 줄어들었기
# 때문에 전체 계산 비용은 전체 차원을 사용하는 단일 헤드 어텐션의 비용과
# 비슷하다.

# %% id="D2LBMKCQTsqH"
class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        "Take in model size and number of heads."
        super(MultiHeadedAttention, self).__init__()
        assert d_model % h == 0
        # We assume d_v always equals d_k
        self.d_k = d_model // h
        self.h = h
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        self.attn = None
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        "Implements Figure 2"
        if mask is not None:
            # Same mask applied to all h heads.
            mask = mask.unsqueeze(1)
        nbatches = query.size(0)

        # 1) Do all the linear projections in batch from d_model => h x d_k
        query, key, value = [
            lin(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
            for lin, x in zip(self.linears, (query, key, value))
        ]

        # 2) Apply attention on all the projected vectors in batch.
        x, self.attn = attention(
            query, key, value, mask=mask, dropout=self.dropout
        )

        # 3) "Concat" using a view and apply a final linear.
        x = (
            x.transpose(1, 2)
            .contiguous()
            .view(nbatches, -1, self.h * self.d_k)
        )
        del query
        del key
        del value
        return self.linears[-1](x)


# %% [markdown] id="EDRba3J3TsqH"
# <a id="applications-of-attention-in-our-model"></a>
#
# ### 우리 모델에서 어텐션의 활용
#
# 트랜스포머는 멀티 헤드 어텐션을 세 가지 서로 다른 방식으로 사용한다:
# 1) "인코더-디코더 어텐션" 레이어에서는 쿼리가 이전 디코더 레이어에서 오고,
# 메모리 키와 값은 인코더의 출력에서 온다. 이를 통해 디코더의 모든 위치가 입력
# 시퀀스의 모든 위치에 주목할 수 있다. 이는
# [(cite)](https://arxiv.org/abs/1609.08144)와 같은 시퀀스-투-시퀀스 모델에서
# 흔히 쓰이는 인코더-디코더 어텐션 메커니즘을 모방한 것이다.
#
#
# 2) 인코더는 셀프 어텐션 레이어를 포함한다. 셀프 어텐션 레이어에서는 모든 키,
# 값, 쿼리가 같은 곳, 이 경우에는 인코더의 이전 레이어 출력에서 온다. 인코더의
# 각 위치는 인코더 이전 레이어의 모든 위치에 주목할 수 있다.
#
#
# 3) 마찬가지로 디코더의 셀프 어텐션 레이어는 디코더의 각 위치가 해당 위치를
# 포함하여 그 이전까지의 모든 위치에 주목할 수 있게 해 준다.
# 자기회귀(auto-regressive) 속성을 유지하려면 디코더에서 왼쪽 방향으로의 정보
# 흐름을 막아야 한다. 이는 스케일드 내적 어텐션 내부에서, softmax의 입력 중
# 허용되지 않는 연결에 해당하는 모든 값을 마스킹하여($-\infty$로 설정하여)
# 구현한다.

# %% [markdown] id="M-en97_GTsqH"
# <a id="position-wise-feed-forward-networks"></a>
#
# ## 위치별 피드포워드 네트워크
#
# 어텐션 서브 레이어 외에도, 인코더와 디코더의 각 레이어는 완전 연결
# 피드포워드 네트워크를 포함하며, 이는 각 위치마다 개별적으로 동일하게
# 적용된다. 이 네트워크는 중간에 ReLU 활성화 함수를 두고 두 번의 선형
# 변환으로 구성된다.
#
# $$\mathrm{FFN}(x)=\max(0, xW_1 + b_1) W_2 + b_2$$
#
# 선형 변환은 서로 다른 위치에 대해 동일하지만, 레이어마다 다른 파라미터를
# 사용한다. 이를 다르게 표현하면 커널 크기가 1인 두 번의 컨볼루션이라고도
# 할 수 있다. 입력과 출력의 차원은 $d_{\text{model}}=512$이고, 내부
# 레이어의 차원은 $d_{ff}=2048$이다.

# %% id="6HHCemCxTsqH"
class PositionwiseFeedForward(nn.Module):
    "Implements FFN equation."

    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(self.w_1(x).relu()))


# %% [markdown] id="dR1YM520TsqH"
# <a id="embeddings-and-softmax"></a>
#
# ## 임베딩과 Softmax
#
# 다른 시퀀스 변환 모델과 마찬가지로, 학습된 임베딩을 사용하여 입력 토큰과 출력
# 토큰을 차원 $d_{\text{model}}$의 벡터로 변환한다. 또한 일반적인 학습된 선형
# 변환과 softmax 함수를 사용하여 디코더 출력을 다음 토큰에 대한 예측 확률로
# 변환한다. 우리 모델에서는 두 임베딩 레이어와 softmax 이전의 선형 변환 사이에
# 동일한 가중치 행렬을 공유하는데, 이는
# [(cite)](https://arxiv.org/abs/1608.05859)과 유사하다. 임베딩 레이어에서는 이
# 가중치에 $\sqrt{d_{\text{model}}}$을 곱한다.

# %% id="pyrChq9qTsqH"
class Embeddings(nn.Module):
    def __init__(self, d_model, vocab):
        super(Embeddings, self).__init__()
        self.lut = nn.Embedding(vocab, d_model)
        self.d_model = d_model

    def forward(self, x):
        return self.lut(x) * math.sqrt(self.d_model)


# %% [markdown] id="vOkdui-cTsqH"
# <a id="positional-encoding"></a>
#
# ## 위치 인코딩
#
# 우리 모델은 순환도 컨볼루션도 포함하지 않으므로, 모델이 시퀀스의 순서를
# 활용하려면 시퀀스 내 토큰의 상대적 또는 절대적 위치에 대한 정보를 어떤
# 식으로든 주입해야 한다. 이를 위해 인코더와 디코더 스택의 맨 아래에서 입력
# 임베딩에 "위치 인코딩"을 더한다. 위치 인코딩은 임베딩과 동일한 차원
# $d_{\text{model}}$을 가지므로 둘을 더할 수 있다. 위치 인코딩에는 학습되는
# 방식과 고정된 방식 등 여러 선택지가 있다
# [(cite)](https://arxiv.org/pdf/1705.03122.pdf).
#
# 이 연구에서는 서로 다른 주파수를 가진 사인 함수와 코사인 함수를 사용한다:
#
# $$PE_{(pos,2i)} = \sin(pos / 10000^{2i/d_{\text{model}}})$$
#
# $$PE_{(pos,2i+1)} = \cos(pos / 10000^{2i/d_{\text{model}}})$$
#
# 여기서 $pos$는 위치이고 $i$는 차원이다. 즉, 위치 인코딩의 각 차원은 하나의
# 사인파에 대응한다. 파장은 $2\pi$에서 $10000 \cdot 2\pi$까지 등비수열을
# 이룬다. 이 함수를 선택한 이유는, 임의의 고정된 오프셋 $k$에 대해
# $PE_{pos+k}$를 $PE_{pos}$의 선형 함수로 표현할 수 있어서 모델이 상대적 위치를
# 기준으로 주목하는 법을 쉽게 학습할 수 있을 것이라고 가정했기 때문이다.
#
# 또한 인코더와 디코더 스택 양쪽 모두에서 임베딩과 위치 인코딩의 합에
# 드롭아웃을 적용한다. 기본 모델의 경우 $P_{drop}=0.1$의 비율을 사용한다.
#
#

# %% id="zaHGD4yJTsqH"
class PositionalEncoding(nn.Module):
    "Implement the PE function."

    def __init__(self, d_model, dropout, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, : x.size(1)].requires_grad_(False)
        return self.dropout(x)


# %% [markdown] id="EfHacTJLTsqH"
#
# > 아래에서 위치 인코딩은 위치에 기반한 사인파를 더한다. 이 파동의
# > 주파수와 오프셋은 각 차원마다 다르다.

# %% id="rnvHk_1QokC6" type="example"
def example_positional():
    pe = PositionalEncoding(20, 0)
    y = pe.forward(torch.zeros(1, 100, 20))

    data = pd.concat(
        [
            pd.DataFrame(
                {
                    "embedding": y[0, :, dim],
                    "dimension": dim,
                    "position": list(range(100)),
                }
            )
            for dim in [4, 5, 6, 7]
        ]
    )

    return (
        alt.Chart(data)
        .mark_line()
        .properties(width=800)
        .encode(x="position", y="embedding", color="dimension:N")
        .interactive()
    )


show_example(example_positional)


# %% [markdown] id="g8rZNCrzTsqI"
#
# 또한 학습되는 위치 임베딩 [(cite)](https://arxiv.org/pdf/1705.03122.pdf)을
# 대신 사용하는 실험도 진행했는데, 두 방식이 거의 동일한 결과를 내는 것을
# 확인했다. 사인파 방식을 선택한 이유는, 이 방식이 학습 중에 접한 것보다 더 긴
# 시퀀스 길이로 모델이 외삽(extrapolate)할 수 있게 해줄 수도 있기 때문이다.

# %% [markdown] id="iwNKCzlyTsqI"
# <a id="full-model"></a>
#
# ## 전체 모델
#
# > 여기서는 하이퍼파라미터로부터 완전한 모델을 만드는 함수를 정의한다.

# %% id="mPe1ES0UTsqI"
def make_model(
    src_vocab, tgt_vocab, N=6, d_model=512, d_ff=2048, h=8, dropout=0.1
):
    "Helper: Construct a model from hyperparameters."
    c = copy.deepcopy
    attn = MultiHeadedAttention(h, d_model)
    ff = PositionwiseFeedForward(d_model, d_ff, dropout)
    position = PositionalEncoding(d_model, dropout)
    model = EncoderDecoder(
        Encoder(EncoderLayer(d_model, c(attn), c(ff), dropout), N),
        Decoder(DecoderLayer(d_model, c(attn), c(attn), c(ff), dropout), N),
        nn.Sequential(Embeddings(d_model, src_vocab), c(position)),
        nn.Sequential(Embeddings(d_model, tgt_vocab), c(position)),
        Generator(d_model, tgt_vocab),
    )

    # This was important from their code.
    # Initialize parameters with Glorot / fan_avg.
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    return model


# %% [markdown]
# <a id="inference"></a>
#
# ## 추론:
#
# > 여기서는 모델의 예측을 생성하기 위해 순전파(forward) 단계를 수행한다.
# 트랜스포머로 입력을 암기해 본다. 보다시피 모델이 아직 학습되지 않았기 때문에
# 출력은 무작위로 생성된다. 다음 튜토리얼에서는 학습 함수를 구현하고, 모델이
# 1부터 10까지의 숫자를 암기하도록 학습시켜 본다.

# %%
def inference_test():
    test_model = make_model(11, 11, 2)
    test_model.eval()
    src = torch.LongTensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
    src_mask = torch.ones(1, 1, 10)

    memory = test_model.encode(src, src_mask)
    ys = torch.zeros(1, 1).type_as(src)

    for i in range(9):
        out = test_model.decode(
            memory, src_mask, ys, subsequent_mask(ys.size(1)).type_as(src.data)
        )
        prob = test_model.generator(out[:, -1])
        _, next_word = torch.max(prob, dim=1)
        next_word = next_word.data[0]
        ys = torch.cat(
            [ys, torch.empty(1, 1).type_as(src.data).fill_(next_word)], dim=1
        )

    print("Example Untrained Model Prediction:", ys)


def run_tests():
    for _ in range(10):
        inference_test()


show_example(run_tests)


# %% [markdown]
# <a id="part-2-model-training"></a>
#
# # 파트 2: 모델 학습
#

# %% [markdown] id="05s6oT9fTsqI"
# <a id="training"></a>
#
# # 학습
#
# 이 절에서는 우리 모델의 학습 방식을 설명한다.

# %% [markdown] id="fTxlofs4TsqI"
#
# > 표준 인코더-디코더 모델을 학습시키는 데 필요한 몇 가지 도구를 소개하기 위해
# > 잠시 멈춰 간단히 살펴본다. 먼저 학습에 사용할 src와 target 문장을 담고
# > 마스크도 함께 구성하는 배치 객체를 정의한다.

# %% [markdown] id="G7SkCenXTsqI"
# <a id="batches-and-masking"></a>
#
# ## 배치와 마스킹
#

# %%
class Batch:
    """Object for holding a batch of data with mask during training."""

    def __init__(self, src, tgt=None, pad=2):  # 2 = <blank>
        self.src = src
        self.src_mask = (src != pad).unsqueeze(-2)
        if tgt is not None:
            self.tgt = tgt[:, :-1]
            self.tgt_y = tgt[:, 1:]
            self.tgt_mask = self.make_std_mask(self.tgt, pad)
            self.ntokens = (self.tgt_y != pad).data.sum()

    @staticmethod
    def make_std_mask(tgt, pad):
        "Create a mask to hide padding and future words."
        tgt_mask = (tgt != pad).unsqueeze(-2)
        tgt_mask = tgt_mask & subsequent_mask(tgt.size(-1)).type_as(
            tgt_mask.data
        )
        return tgt_mask


# %% [markdown] id="cKkw5GjLTsqI"
#
# > 다음으로 손실을 추적하기 위한 범용 학습 및 채점 함수를 만든다. 파라미터
# > 업데이트도 함께 처리하는 범용 손실 계산 함수를 인자로 전달한다.

# %% [markdown] id="Q8zzeUc0TsqJ"
# <a id="training-loop"></a>
#
# ## 학습 루프
#

# %%
class TrainState:
    """Track number of steps, examples, and tokens processed"""

    step: int = 0  # Steps in the current epoch
    accum_step: int = 0  # Number of gradient accumulation steps
    samples: int = 0  # total # of examples used
    tokens: int = 0  # total # of tokens processed


# %% id="2HAZD3hiTsqJ"
def run_epoch(
    data_iter,
    model,
    loss_compute,
    optimizer,
    scheduler,
    mode="train",
    accum_iter=1,
    train_state=TrainState(),
):
    """Train a single epoch"""
    start = time.time()
    total_tokens = 0
    total_loss = 0
    tokens = 0
    n_accum = 0
    for i, batch in enumerate(data_iter):
        out = model.forward(
            batch.src, batch.tgt, batch.src_mask, batch.tgt_mask
        )
        loss, loss_node = loss_compute(out, batch.tgt_y, batch.ntokens)
        # loss_node = loss_node / accum_iter
        if mode == "train" or mode == "train+log":
            loss_node.backward()
            train_state.step += 1
            train_state.samples += batch.src.shape[0]
            train_state.tokens += batch.ntokens
            if i % accum_iter == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                n_accum += 1
                train_state.accum_step += 1
            scheduler.step()

        total_loss += loss
        total_tokens += batch.ntokens
        tokens += batch.ntokens
        if i % 40 == 1 and (mode == "train" or mode == "train+log"):
            lr = optimizer.param_groups[0]["lr"]
            elapsed = time.time() - start
            print(
                (
                    "Epoch Step: %6d | Accumulation Step: %3d | Loss: %6.2f "
                    + "| Tokens / Sec: %7.1f | Learning Rate: %6.1e"
                )
                % (i, n_accum, loss / batch.ntokens, tokens / elapsed, lr)
            )
            start = time.time()
            tokens = 0
        del loss
        del loss_node
    return total_loss / total_tokens, train_state


# %% [markdown] id="aB1IF0foTsqJ"
# <a id="training-data-and-batching"></a>
#
# ## 학습 데이터와 배칭
#
# 약 450만 개의 문장 쌍으로 구성된 표준 WMT 2014 영어-독일어 데이터셋으로
# 학습했다. 문장은 바이트 페어 인코딩(byte-pair encoding)으로 인코딩되었으며,
# 이는 약 37000개의 토큰으로 이루어진 소스-타깃 공유 어휘를 갖는다.
# 영어-프랑스어의 경우, 3600만 개의 문장으로 구성된 훨씬 더 큰 WMT 2014
# 영어-프랑스어 데이터셋을 사용했고, 토큰을 32000개의 워드 피스(word-piece)
# 어휘로 분할했다.
#
#
# 문장 쌍은 대략적인 시퀀스 길이에 따라 함께 배치로 묶었다. 각 학습 배치는 대략
# 25000개의 소스 토큰과 25000개의 타깃 토큰을 포함하는 문장 쌍의 집합으로
# 구성되었다.

# %% [markdown] id="F1mTQatiTsqJ" jp-MarkdownHeadingCollapsed=true
# <a id="hardware-and-schedule"></a>
#
# ## 하드웨어와 학습 일정
#
# 8개의 NVIDIA P100 GPU가 장착된 한 대의 머신에서 모델을 학습했다. 논문 전반에
# 걸쳐 설명한 하이퍼파라미터를 사용하는 기본 모델의 경우, 각 학습 스텝은 약
# 0.4초가 걸렸다. 기본 모델은 총 100,000 스텝, 즉 12시간 동안 학습했다. 큰
# 모델의 경우 스텝당 시간은 1.0초였다. 큰 모델은 300,000 스텝(3.5일) 동안
# 학습했다.

# %% [markdown] id="-utZeuGcTsqJ"
# <a id="optimizer"></a>
#
# ## 옵티마이저
#
# $\beta_1=0.9$, $\beta_2=0.98$, $\epsilon=10^{-9}$로 설정한 Adam 옵티마이저
# [(cite)](https://arxiv.org/abs/1412.6980)를 사용했다. 학습이 진행되는 동안
# 다음 공식에 따라 학습률을 변화시켰다:
#
# $$
# lrate = d_{\text{model}}^{-0.5} \cdot
#   \min({step\_num}^{-0.5},
#     {step\_num} \cdot {warmup\_steps}^{-1.5})
# $$
#
# 이는 처음 $warmup\_steps$번의 학습 스텝 동안에는 학습률을 선형적으로
# 증가시키고, 그 이후에는 스텝 수의 역제곱근에 비례하여 감소시키는 것에
# 해당한다. 여기서는 $warmup\_steps=4000$을 사용했다.

# %% [markdown] id="39FbYnt-TsqJ"
#
# > 참고: 이 부분은 매우 중요하다. 이러한 모델 설정으로 학습해야 한다.

# %% [markdown] id="hlbojFkjTsqJ"
#
# > 서로 다른 모델 크기와 최적화 하이퍼파라미터에 대한 이 모델의 곡선 예시이다.

# %% id="zUz3PdAnVg4o"
def rate(step, model_size, factor, warmup):
    """
    we have to default the step to 1 for LambdaLR function
    to avoid zero raising to negative power.
    """
    if step == 0:
        step = 1
    return factor * (
        model_size ** (-0.5) * min(step ** (-0.5), step * warmup ** (-1.5))
    )


# %% id="l1bnrlnSV8J5"
def example_learning_schedule():
    opts = [
        [512, 1, 4000],  # example 1
        [512, 1, 8000],  # example 2
        [256, 1, 4000],  # example 3
    ]

    dummy_model = torch.nn.Linear(1, 1)
    learning_rates = []

    # we have 3 examples in opts list.
    for idx, example in enumerate(opts):
        # run 20000 epoch for each example
        optimizer = torch.optim.Adam(
            dummy_model.parameters(), lr=1, betas=(0.9, 0.98), eps=1e-9
        )
        lr_scheduler = LambdaLR(
            optimizer=optimizer, lr_lambda=lambda step: rate(step, *example)
        )
        tmp = []
        # take 20K dummy training steps, save the learning rate at each step
        for step in range(20000):
            tmp.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            lr_scheduler.step()
        learning_rates.append(tmp)

    learning_rates = torch.tensor(learning_rates)

    # Enable altair to handle more than 5000 rows
    alt.data_transformers.disable_max_rows()

    opts_data = pd.concat(
        [
            pd.DataFrame(
                {
                    "Learning Rate": learning_rates[warmup_idx, :],
                    "model_size:warmup": ["512:4000", "512:8000", "256:4000"][
                        warmup_idx
                    ],
                    "step": range(20000),
                }
            )
            for warmup_idx in [0, 1, 2]
        ]
    )

    return (
        alt.Chart(opts_data)
        .mark_line()
        .properties(width=600)
        .encode(x="step", y="Learning Rate", color="model_size:warmup:N")
        .interactive()
    )


example_learning_schedule()


# %% [markdown] id="7T1uD15VTsqK"
# <a id="regularization"></a>
#
# ## 규제(Regularization)
#
# <a id="label-smoothing"></a>
#
# ### 레이블 스무딩
#
# 학습 중에는 값이 $\epsilon_{ls}=0.1$인 레이블 스무딩을 적용했다
# [(cite)](https://arxiv.org/abs/1512.00567). 이는 모델이 더 불확실하도록
# 학습하게 만들어 혼잡도(perplexity)를 악화시키지만, 정확도와 BLEU 점수는
# 향상시킨다.

# %% [markdown] id="kNoAVD8bTsqK"
#
# > 레이블 스무딩은 KL 발산 손실(KL div loss)을 사용하여 구현한다.
# > 원-핫(one-hot) 타깃 분포를 사용하는 대신, 정답 단어에 `confidence`의 값을
# > 부여하고 나머지 `smoothing` 질량을 어휘 전체에 분산시킨 분포를 만든다.

# %% id="shU2GyiETsqK"
class LabelSmoothing(nn.Module):
    "Implement label smoothing."

    def __init__(self, size, padding_idx, smoothing=0.0):
        super(LabelSmoothing, self).__init__()
        self.criterion = nn.KLDivLoss(reduction="sum")
        self.padding_idx = padding_idx
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.size = size
        self.true_dist = None

    def forward(self, x, target):
        assert x.size(1) == self.size
        true_dist = x.data.clone()
        true_dist.fill_(self.smoothing / (self.size - 2))
        true_dist.scatter_(1, target.data.unsqueeze(1), self.confidence)
        true_dist[:, self.padding_idx] = 0
        mask = torch.nonzero(target.data == self.padding_idx)
        if mask.dim() > 0:
            true_dist.index_fill_(0, mask.squeeze(), 0.0)
        self.true_dist = true_dist
        return self.criterion(x, true_dist.clone().detach())


# %% [markdown] id="jCxUrlUyTsqK"
#
# > 여기서 확신도에 따라 단어들에 질량이 어떻게 분배되는지에 대한 예시를
# > 볼 수 있다.

# %% id="EZtKaaQNTsqK"
# Example of label smoothing.


def example_label_smoothing():
    crit = LabelSmoothing(5, 0, 0.4)
    predict = torch.FloatTensor(
        [
            [0, 0.2, 0.7, 0.1, 0],
            [0, 0.2, 0.7, 0.1, 0],
            [0, 0.2, 0.7, 0.1, 0],
            [0, 0.2, 0.7, 0.1, 0],
            [0, 0.2, 0.7, 0.1, 0],
        ]
    )
    crit(x=predict.log(), target=torch.LongTensor([2, 1, 0, 3, 3]))
    LS_data = pd.concat(
        [
            pd.DataFrame(
                {
                    "target distribution": crit.true_dist[x, y].flatten(),
                    "columns": y,
                    "rows": x,
                }
            )
            for y in range(5)
            for x in range(5)
        ]
    )

    return (
        alt.Chart(LS_data)
        .mark_rect(color="Blue", opacity=1)
        .properties(height=200, width=200)
        .encode(
            alt.X("columns:O", title=None),
            alt.Y("rows:O", title=None),
            alt.Color(
                "target distribution:Q", scale=alt.Scale(scheme="viridis")
            ),
        )
        .interactive()
    )


show_example(example_label_smoothing)


# %% [markdown] id="CGM8J1veTsqK"
#
# > 레이블 스무딩은 실제로 모델이 특정 선택에 대해 지나치게 확신하게 되면
# > 모델에 페널티를 주기 시작한다.

# %% id="78EHzLP7TsqK"


def loss(x, crit):
    d = x + 3 * 1
    predict = torch.FloatTensor([[0, x / d, 1 / d, 1 / d, 1 / d]])
    return crit(predict.log(), torch.LongTensor([1])).data


def penalization_visualization():
    crit = LabelSmoothing(5, 0, 0.1)
    loss_data = pd.DataFrame(
        {
            "Loss": [loss(x, crit) for x in range(1, 100)],
            "Steps": list(range(99)),
        }
    ).astype("float")

    return (
        alt.Chart(loss_data)
        .mark_line()
        .properties(width=350)
        .encode(
            x="Steps",
            y="Loss",
        )
        .interactive()
    )


show_example(penalization_visualization)


# %% [markdown] id="67lUqeLXTsqK"
# <a id="a-first-example"></a>
#
# # 첫 번째 예제
#
# > 간단한 복사 과제(copy-task)를 시도해 보는 것으로 시작할 수 있다. 작은
# > 어휘에서 무작위로 선택한 입력 기호 집합이 주어졌을 때, 목표는 동일한
# > 기호들을 다시 생성해 내는 것이다.

# %% [markdown] id="jJa-89_pTsqK"
# <a id="synthetic-data"></a>
#
# ## 합성 데이터
#

# %% id="g1aTxeqqTsqK"
def data_gen(V, batch_size, nbatches):
    "Generate random data for a src-tgt copy task."
    for i in range(nbatches):
        data = torch.randint(1, V, size=(batch_size, 10))
        data[:, 0] = 1
        src = data.requires_grad_(False).clone().detach()
        tgt = data.requires_grad_(False).clone().detach()
        yield Batch(src, tgt, 0)


# %% [markdown] id="XTXwD9hUTsqK"
# <a id="loss-computation"></a>
#
# ## 손실 계산
#

# %% id="3J8EJm87TsqK"
class SimpleLossCompute:
    "A simple loss compute and train function."

    def __init__(self, generator, criterion):
        self.generator = generator
        self.criterion = criterion

    def __call__(self, x, y, norm):
        x = self.generator(x)
        sloss = (
            self.criterion(
                x.contiguous().view(-1, x.size(-1)), y.contiguous().view(-1)
            )
            / norm
        )
        return sloss.data * norm, sloss


# %% [markdown] id="eDAI7ELUTsqL"
# <a id="greedy-decoding"></a>
#
# ## 그리디 디코딩
#

# %% [markdown] id="LFkWakplTsqL"
# > 이 코드는 단순함을 위해 그리디 디코딩을 사용하여 번역을 예측한다.
# %% id="N2UOpnT3bIyU"
def greedy_decode(model, src, src_mask, max_len, start_symbol):
    memory = model.encode(src, src_mask)
    ys = torch.zeros(1, 1).fill_(start_symbol).type_as(src.data)
    for i in range(max_len - 1):
        out = model.decode(
            memory, src_mask, ys, subsequent_mask(ys.size(1)).type_as(src.data)
        )
        prob = model.generator(out[:, -1])
        _, next_word = torch.max(prob, dim=1)
        next_word = next_word.data[0]
        ys = torch.cat(
            [ys, torch.zeros(1, 1).type_as(src.data).fill_(next_word)], dim=1
        )
    return ys


# %% id="qgIZ2yEtdYwe"
# Train the simple copy task.


def example_simple_model():
    V = 11
    criterion = LabelSmoothing(size=V, padding_idx=0, smoothing=0.0)
    model = make_model(V, V, N=2)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.5, betas=(0.9, 0.98), eps=1e-9
    )
    lr_scheduler = LambdaLR(
        optimizer=optimizer,
        lr_lambda=lambda step: rate(
            step, model_size=model.src_embed[0].d_model, factor=1.0, warmup=400
        ),
    )

    batch_size = 80
    for epoch in range(20):
        model.train()
        run_epoch(
            data_gen(V, batch_size, 20),
            model,
            SimpleLossCompute(model.generator, criterion),
            optimizer,
            lr_scheduler,
            mode="train",
        )
        model.eval()
        run_epoch(
            data_gen(V, batch_size, 5),
            model,
            SimpleLossCompute(model.generator, criterion),
            DummyOptimizer(),
            DummyScheduler(),
            mode="eval",
        )[0]

    model.eval()
    src = torch.LongTensor([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]])
    max_len = src.shape[1]
    src_mask = torch.ones(1, 1, max_len)
    print(greedy_decode(model, src, src_mask, max_len=max_len, start_symbol=0))


# execute_example(example_simple_model)


# %% [markdown] id="OpuQv2GsTsqL"
# <a id="part-3-a-real-world-example"></a>
#
# # 파트 3: 실제 예제
#
# > 이제 Multi30k 독일어-영어 번역 과제를 사용한 실제 예제를 살펴본다. 이
# > 과제는 논문에서 다룬 WMT 과제보다 훨씬 작지만, 전체 시스템을 잘 보여준다.
# > 또한 멀티 GPU 처리를 사용하여 이를 매우 빠르게 만드는 방법도 보여준다.

# %% [markdown] id="8y9dpfolTsqL"
# <a id="data-loading"></a>
#
# ## 데이터 로딩
#
# > 토큰화를 위해 torchtext와 spacy를 사용하여 데이터셋을 로드한다.

# %%
# Load spacy tokenizer models, download them if they haven't been
# downloaded already


def load_tokenizers():

    try:
        spacy_de = spacy.load("de_core_news_sm")
    except IOError:
        os.system("python -m spacy download de_core_news_sm")
        spacy_de = spacy.load("de_core_news_sm")

    try:
        spacy_en = spacy.load("en_core_web_sm")
    except IOError:
        os.system("python -m spacy download en_core_web_sm")
        spacy_en = spacy.load("en_core_web_sm")

    return spacy_de, spacy_en


# %% id="t4BszXXJTsqL"
def tokenize(text, tokenizer):
    return [tok.text for tok in tokenizer.tokenizer(text)]


def yield_tokens(data_iter, tokenizer, index):
    for from_to_tuple in data_iter:
        yield tokenizer(from_to_tuple[index])


# %% id="jU3kVlV5okC-"


def build_vocabulary(spacy_de, spacy_en):
    def tokenize_de(text):
        return tokenize(text, spacy_de)

    def tokenize_en(text):
        return tokenize(text, spacy_en)

    # NOTE: the Multi30k test split distributed via torchtext is currently
    # corrupted (raw gzip bytes that fail UTF-8 decoding), so it is omitted
    # from vocab construction. train + val cover the vocabulary at min_freq=2;
    # tokens unique to test would fall back to <unk> anyway.
    print("Building German Vocabulary ...")
    train, val, test = datasets.Multi30k(language_pair=("de", "en"))
    vocab_src = build_vocab_from_iterator(
        yield_tokens(train + val, tokenize_de, index=0),
        min_freq=2,
        specials=["<s>", "</s>", "<blank>", "<unk>"],
    )

    print("Building English Vocabulary ...")
    train, val, test = datasets.Multi30k(language_pair=("de", "en"))
    vocab_tgt = build_vocab_from_iterator(
        yield_tokens(train + val, tokenize_en, index=1),
        min_freq=2,
        specials=["<s>", "</s>", "<blank>", "<unk>"],
    )

    vocab_src.set_default_index(vocab_src["<unk>"])
    vocab_tgt.set_default_index(vocab_tgt["<unk>"])

    return vocab_src, vocab_tgt


def load_vocab(spacy_de, spacy_en):
    if not exists("vocab.pt"):
        vocab_src, vocab_tgt = build_vocabulary(spacy_de, spacy_en)
        torch.save((vocab_src, vocab_tgt), "vocab.pt")
    else:
        vocab_src, vocab_tgt = torch.load("vocab.pt")
    print("Finished.\nVocabulary sizes:")
    print(len(vocab_src))
    print(len(vocab_tgt))
    return vocab_src, vocab_tgt


if is_interactive_notebook():
    # global variables used later in the script
    spacy_de, spacy_en = show_example(load_tokenizers)
    vocab_src, vocab_tgt = show_example(load_vocab, args=[spacy_de, spacy_en])


# %% [markdown] id="-l-TFwzfTsqL"
#
# > 배치 구성은 속도에 엄청나게 중요하다. 패딩을 절대적으로 최소화하면서 매우
# > 고르게 나뉜 배치를 갖고자 한다. 이를 위해 torchtext의 기본 배치 처리 방식을
# > 약간 해킹해야 한다. 이 코드는 torchtext의 기본 배치 처리를 패치하여
# > 빈틈없는 배치를 찾을 수 있을 만큼 충분히 많은 문장을 탐색하도록 보장한다.

# %% [markdown] id="kDEj-hCgokC-" jp-MarkdownHeadingCollapsed=true
# <a id="iterators"></a>
#
# ## 이터레이터
#

# %% id="wGsIHFgOokC_"
def collate_batch(
    batch,
    src_pipeline,
    tgt_pipeline,
    src_vocab,
    tgt_vocab,
    device,
    max_padding=128,
    pad_id=2,
):
    bs_id = torch.tensor([0], device=device)  # <s> token id
    eos_id = torch.tensor([1], device=device)  # </s> token id
    src_list, tgt_list = [], []
    for (_src, _tgt) in batch:
        processed_src = torch.cat(
            [
                bs_id,
                torch.tensor(
                    src_vocab(src_pipeline(_src)),
                    dtype=torch.int64,
                    device=device,
                ),
                eos_id,
            ],
            0,
        )
        processed_tgt = torch.cat(
            [
                bs_id,
                torch.tensor(
                    tgt_vocab(tgt_pipeline(_tgt)),
                    dtype=torch.int64,
                    device=device,
                ),
                eos_id,
            ],
            0,
        )
        src_list.append(
            # warning - overwrites values for negative values of padding - len
            pad(
                processed_src,
                (
                    0,
                    max_padding - len(processed_src),
                ),
                value=pad_id,
            )
        )
        tgt_list.append(
            pad(
                processed_tgt,
                (0, max_padding - len(processed_tgt)),
                value=pad_id,
            )
        )

    src = torch.stack(src_list)
    tgt = torch.stack(tgt_list)
    return (src, tgt)


# %% id="ka2Ce_WIokC_"
def create_dataloaders(
    device,
    vocab_src,
    vocab_tgt,
    spacy_de,
    spacy_en,
    batch_size=12000,
    max_padding=128,
    is_distributed=True,
):
    # def create_dataloaders(batch_size=12000):
    def tokenize_de(text):
        return tokenize(text, spacy_de)

    def tokenize_en(text):
        return tokenize(text, spacy_en)

    def collate_fn(batch):
        return collate_batch(
            batch,
            tokenize_de,
            tokenize_en,
            vocab_src,
            vocab_tgt,
            device,
            max_padding=max_padding,
            pad_id=vocab_src.get_stoi()["<blank>"],
        )

    train_iter, valid_iter, test_iter = datasets.Multi30k(
        language_pair=("de", "en")
    )

    train_iter_map = to_map_style_dataset(
        train_iter
    )  # DistributedSampler needs a dataset len()
    train_sampler = (
        DistributedSampler(train_iter_map) if is_distributed else None
    )
    valid_iter_map = to_map_style_dataset(valid_iter)
    valid_sampler = (
        DistributedSampler(valid_iter_map) if is_distributed else None
    )

    train_dataloader = DataLoader(
        train_iter_map,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        collate_fn=collate_fn,
    )
    valid_dataloader = DataLoader(
        valid_iter_map,
        batch_size=batch_size,
        shuffle=(valid_sampler is None),
        sampler=valid_sampler,
        collate_fn=collate_fn,
    )
    return train_dataloader, valid_dataloader


# %% [markdown] id="90qM8RzCTsqM"
# <a id="training-the-system"></a>
#
# ## 시스템 학습
#

# %%
def train_worker(
    gpu,
    ngpus_per_node,
    vocab_src,
    vocab_tgt,
    spacy_de,
    spacy_en,
    config,
    is_distributed=False,
):
    # Distributed training is CUDA-only (NCCL). In the non-distributed case
    # `gpu` is the device object chosen by get_device() (cuda/mps/cpu); in the
    # distributed case it is the CUDA device index for this worker process.
    if is_distributed:
        device = torch.device(f"cuda:{gpu}")
        torch.cuda.set_device(gpu)
    else:
        device = gpu if isinstance(gpu, torch.device) else get_device(gpu)
    print(
        f"Train worker process using device: {device} for training", flush=True
    )

    pad_idx = vocab_tgt["<blank>"]
    d_model = 512
    model = make_model(len(vocab_src), len(vocab_tgt), N=6)
    model.to(device)
    module = model
    is_main_process = True
    if is_distributed:
        dist.init_process_group(
            "nccl", init_method="env://", rank=gpu, world_size=ngpus_per_node
        )
        model = DDP(model, device_ids=[gpu])
        module = model.module
        is_main_process = gpu == 0

    criterion = LabelSmoothing(
        size=len(vocab_tgt), padding_idx=pad_idx, smoothing=0.1
    )
    criterion.to(device)

    train_dataloader, valid_dataloader = create_dataloaders(
        device,
        vocab_src,
        vocab_tgt,
        spacy_de,
        spacy_en,
        batch_size=config["batch_size"] // ngpus_per_node,
        max_padding=config["max_padding"],
        is_distributed=is_distributed,
    )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=config["base_lr"], betas=(0.9, 0.98), eps=1e-9
    )
    lr_scheduler = LambdaLR(
        optimizer=optimizer,
        lr_lambda=lambda step: rate(
            step, d_model, factor=1, warmup=config["warmup"]
        ),
    )
    train_state = TrainState()

    for epoch in range(config["num_epochs"]):
        if is_distributed:
            train_dataloader.sampler.set_epoch(epoch)
            valid_dataloader.sampler.set_epoch(epoch)

        model.train()
        print(f"[{device}] Epoch {epoch} Training ====", flush=True)
        train_mean_loss, train_state = run_epoch(
            (Batch(b[0], b[1], pad_idx) for b in train_dataloader),
            model,
            SimpleLossCompute(module.generator, criterion),
            optimizer,
            lr_scheduler,
            mode="train+log",
            accum_iter=config["accum_iter"],
            train_state=train_state,
        )

        if device.type == "cuda":
            GPUtil.showUtilization()
        if is_main_process:
            file_path = "%s%.2d.pt" % (config["file_prefix"], epoch)
            torch.save(module.state_dict(), file_path)
        if device.type == "cuda":
            torch.cuda.empty_cache()

        print(f"[{device}] Epoch {epoch} Validation ====", flush=True)
        model.eval()
        sloss = run_epoch(
            (Batch(b[0], b[1], pad_idx) for b in valid_dataloader),
            model,
            SimpleLossCompute(module.generator, criterion),
            DummyOptimizer(),
            DummyScheduler(),
            mode="eval",
        )
        print(sloss)
        if is_main_process:
            # [overfit-watch] parseable per-epoch train vs val avg loss
            print(
                "[%s] EPOCH_SUMMARY epoch=%d train_loss=%.4f val_loss=%.4f"
                % (device, epoch, float(train_mean_loss), float(sloss[0])),
                flush=True,
            )
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if is_main_process:
        file_path = "%sfinal.pt" % config["file_prefix"]
        torch.save(module.state_dict(), file_path)


# %%
def train_distributed_model(vocab_src, vocab_tgt, spacy_de, spacy_en, config):
    from the_annotated_transformer import train_worker

    ngpus = torch.cuda.device_count()
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12356"
    print(f"Number of GPUs detected: {ngpus}")
    print("Spawning training processes ...")
    mp.spawn(
        train_worker,
        nprocs=ngpus,
        args=(ngpus, vocab_src, vocab_tgt, spacy_de, spacy_en, config, True),
    )


def train_model(vocab_src, vocab_tgt, spacy_de, spacy_en, config):
    if config["distributed"]:
        train_distributed_model(
            vocab_src, vocab_tgt, spacy_de, spacy_en, config
        )
    else:
        train_worker(
            get_device(),
            1,
            vocab_src,
            vocab_tgt,
            spacy_de,
            spacy_en,
            config,
            False,
        )


def load_trained_model():
    config = {
        "batch_size": 32,
        "distributed": False,
        "num_epochs": 8,
        "accum_iter": 10,
        "base_lr": 1.0,
        "max_padding": 72,
        "warmup": 3000,
        "file_prefix": "multi30k_model_",
    }
    model_path = "multi30k_model_final.pt"
    if not exists(model_path):
        train_model(vocab_src, vocab_tgt, spacy_de, spacy_en, config)

    device = get_device()
    model = make_model(len(vocab_src), len(vocab_tgt), N=6)
    model.load_state_dict(
        torch.load("multi30k_model_final.pt", map_location=device)
    )
    model.to(device)
    return model


if is_interactive_notebook():
    model = load_trained_model()


# %% [markdown] id="RZK_VjDPTsqN"
#
# > 학습이 끝나면 모델을 디코딩하여 번역 결과 집합을 생성할 수 있다. 여기서는
# > 단순히 검증 세트의 첫 번째 문장을 번역한다. 이 데이터셋은 꽤 작기 때문에
# > 그리디 탐색을 사용한 번역도 상당히 정확하다.

# %% [markdown] id="L50i0iEXTsqN"
# <a id="additional-components-bpe-search-averaging"></a>
#
# # 추가 구성 요소: BPE, 탐색, 평균화
#

# %% [markdown] id="NBx1C2_NTsqN"
#
# > 여기까지로 트랜스포머 모델 자체는 대부분 다루었다. 명시적으로 다루지 않은
# > 측면이 네 가지 있다. 이러한 추가 기능들은 모두
# > [OpenNMT-py](https://github.com/opennmt/opennmt-py)에 구현해 두었다.
#
#

# %% [markdown] id="UpqV1mWnTsqN"
#
# > 1) BPE / 워드 피스(Word-piece): 라이브러리를 사용하여 먼저 데이터를
# > 서브워드 단위로 전처리할 수 있다. Rico Sennrich의
# > [subword-nmt](https://github.com/rsennrich/subword-nmt) 구현을 참고하라.
# > 이러한 모델은 학습 데이터를 다음과 같은 형태로 변환한다:

# %% [markdown] id="hwJ_9J0BTsqN"
# ▁Die ▁Protokoll datei ▁kann ▁ heimlich ▁per ▁E - Mail ▁oder ▁FTP
# ▁an ▁einen ▁bestimmte n ▁Empfänger ▁gesendet ▁werden .

# %% [markdown] id="9HwejYkpTsqN"
#
# > 2) 공유 임베딩(Shared Embeddings): 공유 어휘와 함께 BPE를 사용할 때, 소스 /
# > 타깃 / 생성기(generator) 사이에서 동일한 가중치 벡터를 공유할 수 있다.
# > 자세한 내용은 [(cite)](https://arxiv.org/abs/1608.05859)를 참고하라. 이것을
# > 모델에 추가하려면 간단히 다음과 같이 하면 된다:

# %% id="tb3j3CYLTsqN"
if False:
    model.src_embed[0].lut.weight = model.tgt_embeddings[0].lut.weight
    model.generator.lut.weight = model.tgt_embed[0].lut.weight


# %% [markdown] id="xDKJsSwRTsqN"
#
# > 3) 빔 탐색(Beam Search): 이것은 여기서 다루기에는 다소 복잡하다. PyTorch
# > 구현은 [OpenNMT-py](https://github.com/OpenNMT/OpenNMT-py/)를 참고하라.
#

# %% [markdown] id="wf3vVYGZTsqN"
#
# > 4) 모델 평균화: 논문에서는 앙상블 효과를 만들기 위해 마지막 k개의
# > 체크포인트를 평균화한다. 여러 개의 모델이 있다면 학습 이후에 이를 수행할
# > 수 있다:

# %% id="hAFEa78JokDB"
def average(model, models):
    "Average models into model"
    for ps in zip(*[m.params() for m in [model] + models]):
        ps[0].copy_(torch.sum(*ps[1:]) / len(ps[1:]))


# %% [markdown] id="Kz5BYJ9sTsqO"
# <a id="results"></a>
#
# # 결과
#
# WMT 2014 영어-독일어 번역 과제에서, 큰 트랜스포머 모델(표 2의 Transformer
# (big))은 이전에 보고된 최고 모델들(앙상블 포함)을 2.0 BLEU 이상 능가하여,
# 28.4라는 새로운 최첨단(state-of-the-art) BLEU 점수를 수립했다. 이 모델의
# 구성은 표 3의 맨 아래 줄에 나와 있다. 학습에는 8개의 P100 GPU로 3.5일이
# 걸렸다. 우리의 기본 모델조차도 이전에 발표된 모든 모델과 앙상블을 능가하며,
# 그것도 경쟁 모델들의 학습 비용의 일부에 불과한 비용으로 그렇게 했다.
#
# WMT 2014 영어-프랑스어 번역 과제에서는, 우리의 큰 모델이 41.0의 BLEU 점수를
# 달성하여, 이전 최첨단 모델의 학습 비용의 1/4 미만으로 이전에 발표된 모든 단일
# 모델을 능가했다. 영어-프랑스어용으로 학습한 Transformer (big) 모델은 드롭아웃
# 비율로 0.3 대신 Pdrop = 0.1을 사용했다.
#

# %% [markdown]
# ![](images/results.png)

# %% [markdown] id="cPcnsHvQTsqO"
#
#
# > 앞 절의 추가 확장을 적용하면, OpenNMT-py 복제 구현은 EN-DE WMT에서 26.9에
# > 도달한다. 여기서는 그 파라미터들을 우리의 재구현에 불러왔다.

# %%
# Load data and model for output checks


# %%
def check_outputs(
    valid_dataloader,
    model,
    vocab_src,
    vocab_tgt,
    n_examples=15,
    pad_idx=2,
    eos_string="</s>",
):
    results = [()] * n_examples
    for idx in range(n_examples):
        print("\nExample %d ========\n" % idx)
        b = next(iter(valid_dataloader))
        rb = Batch(b[0], b[1], pad_idx)
        greedy_decode(model, rb.src, rb.src_mask, 64, 0)[0]

        src_tokens = [
            vocab_src.get_itos()[x] for x in rb.src[0] if x != pad_idx
        ]
        tgt_tokens = [
            vocab_tgt.get_itos()[x] for x in rb.tgt[0] if x != pad_idx
        ]

        print(
            "Source Text (Input)        : "
            + " ".join(src_tokens).replace("\n", "")
        )
        print(
            "Target Text (Ground Truth) : "
            + " ".join(tgt_tokens).replace("\n", "")
        )
        model_out = greedy_decode(model, rb.src, rb.src_mask, 72, 0)[0]
        model_txt = (
            " ".join(
                [vocab_tgt.get_itos()[x] for x in model_out if x != pad_idx]
            ).split(eos_string, 1)[0]
            + eos_string
        )
        print("Model Output               : " + model_txt.replace("\n", ""))
        results[idx] = (rb, src_tokens, tgt_tokens, model_out, model_txt)
    return results


def run_model_example(n_examples=5):
    global vocab_src, vocab_tgt, spacy_de, spacy_en

    device = get_device()
    print(f"Using device: {device}")

    print("Preparing Data ...")
    _, valid_dataloader = create_dataloaders(
        device,
        vocab_src,
        vocab_tgt,
        spacy_de,
        spacy_en,
        batch_size=1,
        is_distributed=False,
    )

    print("Loading Trained Model ...")

    model = make_model(len(vocab_src), len(vocab_tgt), N=6)
    model.load_state_dict(
        torch.load("multi30k_model_final.pt", map_location=device)
    )
    model.to(device)

    print("Checking Model Outputs:")
    example_data = check_outputs(
        valid_dataloader, model, vocab_src, vocab_tgt, n_examples=n_examples
    )
    return model, example_data


# execute_example(run_model_example)


# %% [markdown] id="0ZkkNTKLTsqO"
# <a id="attention-visualization"></a>
#
# ## 어텐션 시각화
#
# > 그리디 디코더만으로도 번역 결과가 꽤 좋아 보인다. 이를 더 시각화하여
# > 어텐션의 각 레이어에서 무슨 일이 일어나고 있는지 살펴볼 수 있다.

# %%
def mtx2df(m, max_row, max_col, row_tokens, col_tokens):
    "convert a dense matrix to a data frame with row and column indices"
    return pd.DataFrame(
        [
            (
                r,
                c,
                float(m[r, c]),
                "%.3d %s"
                % (r, row_tokens[r] if len(row_tokens) > r else "<blank>"),
                "%.3d %s"
                % (c, col_tokens[c] if len(col_tokens) > c else "<blank>"),
            )
            for r in range(m.shape[0])
            for c in range(m.shape[1])
            if r < max_row and c < max_col
        ],
        # if float(m[r,c]) != 0 and r < max_row and c < max_col],
        columns=["row", "column", "value", "row_token", "col_token"],
    )


def attn_map(attn, layer, head, row_tokens, col_tokens, max_dim=30):
    df = mtx2df(
        attn[0, head].data,
        max_dim,
        max_dim,
        row_tokens,
        col_tokens,
    )
    return (
        alt.Chart(data=df)
        .mark_rect()
        .encode(
            x=alt.X("col_token", axis=alt.Axis(title="")),
            y=alt.Y("row_token", axis=alt.Axis(title="")),
            color="value",
            tooltip=["row", "column", "value", "row_token", "col_token"],
        )
        .properties(height=400, width=400)
        .interactive()
    )


# %%
def get_encoder(model, layer):
    return model.encoder.layers[layer].self_attn.attn


def get_decoder_self(model, layer):
    return model.decoder.layers[layer].self_attn.attn


def get_decoder_src(model, layer):
    return model.decoder.layers[layer].src_attn.attn


def visualize_layer(model, layer, getter_fn, ntokens, row_tokens, col_tokens):
    # ntokens = last_example[0].ntokens
    attn = getter_fn(model, layer)
    n_heads = attn.shape[1]
    charts = [
        attn_map(
            attn,
            0,
            h,
            row_tokens=row_tokens,
            col_tokens=col_tokens,
            max_dim=ntokens,
        )
        for h in range(n_heads)
    ]
    assert n_heads == 8
    return alt.vconcat(
        charts[0]
        # | charts[1]
        | charts[2]
        # | charts[3]
        | charts[4]
        # | charts[5]
        | charts[6]
        # | charts[7]
        # layer + 1 due to 0-indexing
    ).properties(title="Layer %d" % (layer + 1))


# %% [markdown]
# <a id="encoder-self-attention"></a>
#
# ## 인코더 셀프 어텐션
#

# %%
def viz_encoder_self():
    model, example_data = run_model_example(n_examples=1)
    example = example_data[
        len(example_data) - 1
    ]  # batch object for the final example

    layer_viz = [
        visualize_layer(
            model, layer, get_encoder, len(example[1]), example[1], example[1]
        )
        for layer in range(6)
    ]
    return alt.hconcat(
        layer_viz[0]
        # & layer_viz[1]
        & layer_viz[2]
        # & layer_viz[3]
        & layer_viz[4]
        # & layer_viz[5]
    )


show_example(viz_encoder_self)


# %% [markdown]
# <a id="decoder-self-attention"></a>
#
# ## 디코더 셀프 어텐션
#

# %%
def viz_decoder_self():
    model, example_data = run_model_example(n_examples=1)
    example = example_data[len(example_data) - 1]

    layer_viz = [
        visualize_layer(
            model,
            layer,
            get_decoder_self,
            len(example[1]),
            example[1],
            example[1],
        )
        for layer in range(6)
    ]
    return alt.hconcat(
        layer_viz[0]
        & layer_viz[1]
        & layer_viz[2]
        & layer_viz[3]
        & layer_viz[4]
        & layer_viz[5]
    )


show_example(viz_decoder_self)


# %% [markdown]
# <a id="decoder-src-attention"></a>
#
# ## 디코더 소스 어텐션
#

# %%
def viz_decoder_src():
    model, example_data = run_model_example(n_examples=1)
    example = example_data[len(example_data) - 1]

    layer_viz = [
        visualize_layer(
            model,
            layer,
            get_decoder_src,
            max(len(example[1]), len(example[2])),
            example[1],
            example[2],
        )
        for layer in range(6)
    ]
    return alt.hconcat(
        layer_viz[0]
        & layer_viz[1]
        & layer_viz[2]
        & layer_viz[3]
        & layer_viz[4]
        & layer_viz[5]
    )


show_example(viz_decoder_src)

# %% [markdown] id="nSseuCcATsqO"
# <a id="conclusion"></a>
#
# # 결론
#
#  이 코드가 향후 연구에 유용하기를 바란다. 문제가 있으면 언제든 연락 바란다.
#
#
#  감사합니다,
#  Sasha Rush, Austin Huang, Suraj Subramanian, Jonathan Sum, Khalid Almubarak,
#  Stella Biderman
