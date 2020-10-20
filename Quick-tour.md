🤗 Transformers 라이브러리의 특징에 대해 빠르게 살펴봅시다. 본 라이브러리는 감정 분석과 같은 NLU(자연어 이해) task와 텍스트 자동 완성 기능, 언어 번역과 같은 NLG(자연어 생성)과 같은 task에 관한 사전학습된(pretrained) 모델을 다운로드합니다!

첫 째로, 사전학습된 모델을 추론에 빠르게 사용할 API를 어떻게 쉽게 사용할지 살펴보겠습니다. 그 다음으로 조금 깊이있게 살펴보고 본 라이브러리로 모델을 어떻게 호출할 지, 당신의 데이터를 어떻게 처리할 지도 다룹니다.

| Note | 본래 Hugging Face의 tutorial엔 `Pytorch`, `Tensorflow`를 선택할 수 있는 변경 버튼이 존재했으나, 본 번역본에서는 `Pytorch`만 다룰 예정입니다. |
|------|----------------------------------------------------------------------------------------------------------------------------------------------|

### Getting started on a task with a pipeline

주어진 task에서 가장 쉽게 pretrained model을 사용하는 방법은 `pipeline()`을 사용하는 것입니다. 🤗 Transformers는 아래와 같은 task를 제공하고 별도의 설치나 구성이 필요없습니다. (out of the box)
- 감정 분석(Sentiment Analysis): text가 긍정인가 부정인가?
- 텍스트 생성(Text Generation) \<In English\>: prompt를 제공하면 모델이 즉시 다음을 생성함
- 객체명 인식(Name entity recognition) \<NER\>: 입력 문장에 대해 각 단어를 나타내는 엔티티(사람, 장소 등)로 레이블을 지정
- 질의응답(Question Answering): context와 질문이 모델에 주어지면 context로부터 답변을 추출
- 빈칸 채우기(Filling masked text): 주어진 문장에서 가려진 단어([MASK])를 채워줌
- 요약(Summarizatoin): 긴 text에 대한 요약을 생성
- 번역(Translation): 다른 언어의 텍스트를 번역
- 특징 추출(Feature Extraction): 텍스트에 대한 텐서 표현을 반환

자, 감정 분석에 대한 예시로 시작해봅시다. (다른 task들은 [여기](https://huggingface.co/transformers/task_summary.html)에서 다룹니다.)

```python
from transformers import pipeline
classifier = pipeline('sentiment-analysis')
```

위 명령어를 처음 입력했다면 사전 학습 모델과 토크나이져가 다운로드되며 캐쉬에 기록됩니다. 토크나이져는 텍스트가 모델의 입력으로 들어갈 수 있게 처리해주는 역할을 수행하며, 모델은 합리적인 예측을 만들어 냅니다. `pipeline`은 이를 한꺼번에 처리하며 예측값을 읽을 수 있게 만들어줍니다. 예를 들어,

```python
classifier('We are very happy to show you the 🤗 Transformers library.')
```
```
[{'label': 'POSITIVE', 'score': 0.9997795224189758}]
```

놀랍군요! 당신은 이 `pipeline`에 _batch_ 처럼 문장들의 list를 입력으로 넣어줄 수 있고 모델은 아래와 같이 dictionary들의 list를 반환합니다.

```python
results = classifier(
    ["We are very happy to show you the 🤗 Transformers library.",
     "We hope you don't hate it."]
)

for result in results:
    print(f"label: {result['label']}, with score: {round(result['score'], 4)}")
```
```
label: POSITIVE, with score: 0.9998
label: NEGATIVE, with score: 0.5309
```

위의 결과에서,'We hope you don't hate it.'은 부정으로 분류됐으나 확률은 중립에 가깝습니다.

default로 이 pipeline은 `distillbert-base-uncased-finetuned-sst-2-english`라는 모델을 다운로드합니다. [model hub](https://huggingface.co/distilbert-base-uncased-finetuned-sst-2-english)를 통해서 자세한 내용을 살펴볼 수 있습니다. 이 모델은 [DistillBERT](https://huggingface.co/transformers/model_doc/distilbert.html)라는 아키텍쳐를 사용하며 감정분석을 위해 `SST-2` 데이터셋에서 fine-tune 됐습니다.

자, 위와 다른 모델을 사용해봅시다! 예를 들어, 프랑스어로 학습된 모델이요. 우리는 [model hub](https://huggingface.co/models)을 통해 다양한 연구소의 다양한 데이터에서 사전학습된 모델들을 찾을 수 있습니다(특정 데이터셋에서 fine-tune시킨 community model들 또한 있습니다). `French`와 `text-classification`이라는 tag로 아래의 모델을 찾았다고 가정, 사용해봅시다.

```python
classifier = pipeline(
    'sentiment-analysis', 
    model="nlptown/bert-base-multilingual-uncased-sentiment"
)
```

분류기는 영어, 프랑스어, 네덜란드어, 독일어, 이탈리아어, 스페인어까지 다룰 수 있습니다! 사전 훈련 된 모델을 저장 한 로컬 폴더로 해당 이름을 바꿀 수도 있습니다 (아래 참조). 모델 객체 및 관련된 토크나이져를 전달하는 것도 가능합니다.

자, 위를 위한 두 개의 클래스를 살펴봅시다. 첫 번쨰는 `AutoTokenizer`입니다. 이는 우리가 사용할 모델에 관련된 tokenizer를 다운로드하고 이를 초기화해주는 클래스입니다. 두 번째는 `AutoModelForSequenceClassification` (or `TFAutoModelForSequenceClassification`)입니다. 이는 모델을 다운로드하는 클래스고 명심하십쇼! 다른 태스크에 huggingface transformer를 이용하려 한다면, 모델의 class가 이에 따라 달라집니다. [task sumamry](https://huggingface.co/transformers/task_summary.html)문서를 참고하세요

```python
from transformers import AutoTokenizer
from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    AutoModelForMultipleChoice,
    AutoModelForPreTraining,
    AutoModelForQuestionAnswering,
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoModelWithLMHead
)
```

```python
model_name = "nlptown/bert-base-multilingual-uncased-sentiment"
model = AutoModelForSequenceClassification.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)
classifier = pipeline('sentiment-analysis', model=model, tokenizer=tokenizer)
```
당신의 데이터에 맞는 사전학습 모델을 찾지 못했을 경우, 당신의 데이터를 fine-tune시킬 필요가 있습니다. [example](https://huggingface.co/transformers/examples.html)문서에 자세히 명시해뒀습니다. 아, 하신 후에 [model sharing](https://huggingface.co/transformers/model_sharing.html) 해주시는 것 잊으시면 안됩니다!!