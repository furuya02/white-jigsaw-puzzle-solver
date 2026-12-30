"""LLM（Claude）に任せる役は、実況の 1 つだけ。white.py に --llm を付けたときだけ使う。

  commentary  解いた記録を読んで、どこがすんなり進み、どこで苦労したかを文章にする

ピースを置く処理は、LLM を呼ばずにプログラムだけで行う。画像は送らず、記録の数字だけを渡す。
Amazon Bedrock 経由で呼ぶ。AWS の認証情報が有効なコンソールから起動する（pip install "anthropic[bedrock]" が必要）。
リージョンは環境変数 AWS_REGION（無ければ AWS_DEFAULT_REGION、どちらも無ければ ap-northeast-1）。
"""
import json
import os

from anthropic import AnthropicBedrockMantle

# モデルは環境変数 JIGSAW_LLM_MODEL で変えられる。既定は、Amazon Bedrock で申請なしに使える Claude Opus 4.8
MODEL = os.environ.get("JIGSAW_LLM_MODEL", "anthropic.claude-opus-4-8")
client = AnthropicBedrockMantle(aws_region=os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "ap-northeast-1")
SCHEMA = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"], "additionalProperties": False}


def commentary(record):
    """解いた記録（record）を読んで、どこで苦労したかを 3〜4 文で。戻り値は（文章、入力のトークン数、出力のトークン数）"""
    r = client.messages.create(
        model=MODEL, max_tokens=16000,
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": f"""絵の無い、真っ白なジグソーパズルを、プログラムがピースの形だけを手がかりに解きました。
決めた順番で 1 枚ずつ置き、隣と形が合うピースが無くなったら、1 枚戻って別のピースを試す方法です。
下の記録を読んで、どこがすんなり進み、どこで苦労したかを、3〜4 文の日本語で解説してください。数字は記録にあるものだけを使ってください。

{json.dumps(record, ensure_ascii=False)}"""}])
    if r.stop_reason == "refusal":
        raise RuntimeError("モデルが応答を断りました")
    return json.loads(next(b.text for b in r.content if b.type == "text"))["text"], r.usage.input_tokens, r.usage.output_tokens
