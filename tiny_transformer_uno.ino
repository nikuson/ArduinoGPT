#include <Arduino.h>
#include <avr/pgmspace.h>
#include <math.h>

#include "tiny_model.h"

const float INV_SQRT_D = 0.40824829046f; // 1/sqrt(6)
const uint8_t MAX_GENERATE = 120;

char inputBuf[140];
uint8_t inputPos = 0;

uint8_t ctx[CONTEXT_SIZE];
uint8_t ctxLen = 0;

float x0[CONTEXT_SIZE][D_MODEL];
float x1[CONTEXT_SIZE][D_MODEL];
float qv[D_MODEL];
float kv[D_MODEL];
float vv[D_MODEL];
float att[D_MODEL];
float proj[D_MODEL];
float scores[CONTEXT_SIZE];
float ff1[FF_DIM];
float ff2[D_MODEL];
float logits[VOCAB_SIZE];

int8_t readQ(const int8_t* arr, uint16_t idx) {
  return (int8_t)pgm_read_byte_near(arr + idx);
}

uint8_t charToId(char c) {
  for (uint8_t i = 0; i < VOCAB_SIZE; i++) {
    if (VOCAB[i] == c) return i;
  }
  return 0; // space for unknown chars
}

char idToChar(uint8_t id) {
  if (id < VOCAB_SIZE) return VOCAB[id];
  return ' ';
}

void appendCtx(uint8_t tok) {
  if (ctxLen < CONTEXT_SIZE) {
    ctx[ctxLen++] = tok;
    return;
  }

  for (uint8_t i = 1; i < CONTEXT_SIZE; i++) {
    ctx[i - 1] = ctx[i];
  }
  ctx[CONTEXT_SIZE - 1] = tok;
}

float dotVec(const float* a, const float* b, uint8_t n) {
  float acc = 0.0f;
  for (uint8_t i = 0; i < n; i++) {
    acc += a[i] * b[i];
  }
  return acc;
}

void matvecQ(const float* in, const int8_t* w, float scale, uint8_t inDim, uint8_t outDim, float* out) {
  for (uint8_t o = 0; o < outDim; o++) {
    float acc = 0.0f;
    for (uint8_t i = 0; i < inDim; i++) {
      uint16_t idx = (uint16_t)i * outDim + o;
      acc += in[i] * (float)readQ(w, idx);
    }
    out[o] = acc * scale;
  }
}

void softmax(float* arr, uint8_t n) {
  float m = arr[0];
  for (uint8_t i = 1; i < n; i++) {
    if (arr[i] > m) m = arr[i];
  }

  float s = 0.0f;
  for (uint8_t i = 0; i < n; i++) {
    arr[i] = expf(arr[i] - m);
    s += arr[i];
  }

  float inv = 1.0f / (s + 1e-6f);
  for (uint8_t i = 0; i < n; i++) {
    arr[i] *= inv;
  }
}

void buildTokenWithPos(uint8_t token, uint8_t pos, float* out) {
  for (uint8_t d = 0; d < D_MODEL; d++) {
    float te = (float)readQ(TOK_EMB_Q, (uint16_t)token * D_MODEL + d) * S_TOK_EMB_Q;
    float pe = (float)readQ(POS_EMB_Q, (uint16_t)pos * D_MODEL + d) * S_POS_EMB_Q;
    out[d] = te + pe;
  }
}

void forwardNext(const uint8_t* tokens, uint8_t len, float* outLogits) {
  if (len == 0) return;

  for (uint8_t t = 0; t < len; t++) {
    buildTokenWithPos(tokens[t], t, x0[t]);
  }

  // Attention block: x1 = x0 + Attn(x0)
  for (uint8_t t = 0; t < len; t++) {
    matvecQ(x0[t], WQ_Q, S_WQ_Q, D_MODEL, D_MODEL, qv);

    for (uint8_t j = 0; j <= t; j++) {
      matvecQ(x0[j], WK_Q, S_WK_Q, D_MODEL, D_MODEL, kv);
      scores[j] = dotVec(qv, kv, D_MODEL) * INV_SQRT_D;
    }
    softmax(scores, t + 1);

    for (uint8_t d = 0; d < D_MODEL; d++) att[d] = 0.0f;

    for (uint8_t j = 0; j <= t; j++) {
      matvecQ(x0[j], WV_Q, S_WV_Q, D_MODEL, D_MODEL, vv);
      float w = scores[j];
      for (uint8_t d = 0; d < D_MODEL; d++) {
        att[d] += w * vv[d];
      }
    }

    matvecQ(att, WO_Q, S_WO_Q, D_MODEL, D_MODEL, proj);
    for (uint8_t d = 0; d < D_MODEL; d++) {
      x1[t][d] = x0[t][d] + proj[d];
    }
  }

  // Feed-forward block: x1 = x1 + FFN(x1)
  for (uint8_t t = 0; t < len; t++) {
    matvecQ(x1[t], W1_Q, S_W1_Q, D_MODEL, FF_DIM, ff1);
    for (uint8_t h = 0; h < FF_DIM; h++) {
      if (ff1[h] < 0.0f) ff1[h] = 0.0f;
    }

    matvecQ(ff1, W2_Q, S_W2_Q, FF_DIM, D_MODEL, ff2);
    for (uint8_t d = 0; d < D_MODEL; d++) {
      x1[t][d] += ff2[d];
    }
  }

  // Final logits for last position
  const float* xlast = x1[len - 1];
  for (uint8_t v = 0; v < VOCAB_SIZE; v++) {
    float acc = 0.0f;
    for (uint8_t d = 0; d < D_MODEL; d++) {
      acc += xlast[d] * (float)readQ(LM_HEAD_Q, (uint16_t)d * VOCAB_SIZE + v);
    }
    float b = (float)readQ(LM_BIAS_Q, v) * S_LM_BIAS_Q;
    outLogits[v] = acc * S_LM_HEAD_Q + b;
  }
}

uint8_t sampleToken(float* l) {
  const float temperature = 0.9f;

  float m = l[0] / temperature;
  for (uint8_t i = 1; i < VOCAB_SIZE; i++) {
    float v = l[i] / temperature;
    if (v > m) m = v;
  }

  float sum = 0.0f;
  for (uint8_t i = 0; i < VOCAB_SIZE; i++) {
    l[i] = expf((l[i] / temperature) - m);
    sum += l[i];
  }

  float r = ((float)random(1, 10000) / 10000.0f) * sum;
  float acc = 0.0f;
  for (uint8_t i = 0; i < VOCAB_SIZE; i++) {
    acc += l[i];
    if (r <= acc) return i;
  }
  return VOCAB_SIZE - 1;
}

void toLowerAscii(char* s) {
  for (uint8_t i = 0; s[i] != '\0'; i++) {
    if (s[i] >= 'A' && s[i] <= 'Z') s[i] = s[i] - 'A' + 'a';
  }
}

void handlePrompt(char* line) {
  toLowerAscii(line);

  ctxLen = 0;
  for (uint8_t i = 0; line[i] != '\0'; i++) {
    appendCtx(charToId(line[i]));
  }

  if (ctxLen == 0) appendCtx(0);

  Serial.print(F("you> "));
  Serial.println(line);
  Serial.print(F("tiny-llm> "));

  for (uint8_t i = 0; i < MAX_GENERATE; i++) {
    forwardNext(ctx, ctxLen, logits);
    uint8_t nextTok = sampleToken(logits);
    char out = idToChar(nextTok);

    if (out == '\n') {
      Serial.println();
      return;
    }

    Serial.print(out);
    appendCtx(nextTok);
  }

  Serial.println();
}

void setup() {
  Serial.begin(115200);
  while (!Serial) {
    ;
  }

  randomSeed(analogRead(A0));

  Serial.println(F("Tiny Transformer LLM on Arduino UNO"));
  Serial.println(F("Type lowercase english/translit text and press Enter."));
  Serial.println(F("Example: hello | privet kak dela | arduino uno"));
  Serial.println();
}

void loop() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\r') continue;

    if (c == '\n') {
      inputBuf[inputPos] = '\0';
      handlePrompt(inputBuf);
      inputPos = 0;
      continue;
    }

    if (inputPos < sizeof(inputBuf) - 1) {
      inputBuf[inputPos++] = c;
    }
  }
}
