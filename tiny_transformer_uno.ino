#include <Arduino.h>
#include <avr/pgmspace.h>
#include <math.h>

#include "tiny_model.h"

const uint8_t MAX_GENERATE = 140;
const uint8_t TOP_K = 8;
const uint8_t REP_WINDOW = 28;
const float TEMPERATURE = 0.85f;
const float REP_PENALTY = 1.15f;

char inputBuf[180];
uint8_t inputPos = 0;

uint8_t ctxTokens[CONTEXT_SIZE];
uint8_t ctxLen = 0;

uint8_t recentTokens[REP_WINDOW];
uint8_t recentLen = 0;

float kCache[CONTEXT_SIZE][D_MODEL];
float vCache[CONTEXT_SIZE][D_MODEL];

float xVec[D_MODEL];
float xNorm[D_MODEL];
float qVec[D_MODEL];
float attVec[D_MODEL];
float proj[D_MODEL];
float ff1[FF_DIM];
float ff2[D_MODEL];
float scores[CONTEXT_SIZE];
float logits[VOCAB_SIZE];

int8_t readQ(const int8_t* arr, uint16_t idx) {
  return (int8_t)pgm_read_byte_near(arr + idx);
}

uint8_t charToId(char c) {
  for (uint8_t i = 0; i < VOCAB_SIZE; i++) {
    if (VOCAB[i] == c) return i;
  }
  return 0;
}

char idToChar(uint8_t id) {
  if (id < VOCAB_SIZE) return VOCAB[id];
  return ' ';
}

void toLowerAscii(char* s) {
  for (uint8_t i = 0; s[i] != '\0'; i++) {
    if (s[i] >= 'A' && s[i] <= 'Z') s[i] = s[i] - 'A' + 'a';
  }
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

float dotVec(const float* a, const float* b, uint8_t n) {
  float acc = 0.0f;
  for (uint8_t i = 0; i < n; i++) {
    acc += a[i] * b[i];
  }
  return acc;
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

void rmsNorm(const float* in, const int8_t* gq, float scaleG, float* out) {
  float sumSq = 0.0f;
  for (uint8_t d = 0; d < D_MODEL; d++) {
    sumSq += in[d] * in[d];
  }
  float inv = 1.0f / sqrtf((sumSq / (float)D_MODEL) + 1e-5f);

  for (uint8_t d = 0; d < D_MODEL; d++) {
    float g = (float)readQ(gq, d) * scaleG;
    out[d] = in[d] * inv * g;
  }
}

void buildTokenWithPos(uint8_t tok, uint8_t pos, float* out) {
  for (uint8_t d = 0; d < D_MODEL; d++) {
    float te = (float)readQ(TOK_EMB_Q, (uint16_t)tok * D_MODEL + d) * S_TOK_EMB_Q;
    float pe = (float)readQ(POS_EMB_Q, (uint16_t)pos * D_MODEL + d) * S_POS_EMB_Q;
    out[d] = te + pe;
  }
}

void clearRecent() {
  recentLen = 0;
}

void pushRecent(uint8_t tok) {
  if (recentLen < REP_WINDOW) {
    recentTokens[recentLen++] = tok;
    return;
  }

  for (uint8_t i = 1; i < REP_WINDOW; i++) {
    recentTokens[i - 1] = recentTokens[i];
  }
  recentTokens[REP_WINDOW - 1] = tok;
}

void resetContext() {
  ctxLen = 0;
}

void rebuildCache() {
  for (uint8_t pos = 0; pos < ctxLen; pos++) {
    buildTokenWithPos(ctxTokens[pos], pos, xVec);
    rmsNorm(xVec, RMS1_G_Q, S_RMS1_G_Q, xNorm);

    matvecQ(xNorm, WK_Q, S_WK_Q, D_MODEL, D_MODEL, kCache[pos]);
    matvecQ(xNorm, WV_Q, S_WV_Q, D_MODEL, D_MODEL, vCache[pos]);
  }
}

void pushTokenToContext(uint8_t tok) {
  if (ctxLen < CONTEXT_SIZE) {
    ctxTokens[ctxLen] = tok;

    buildTokenWithPos(tok, ctxLen, xVec);
    rmsNorm(xVec, RMS1_G_Q, S_RMS1_G_Q, xNorm);
    matvecQ(xNorm, WK_Q, S_WK_Q, D_MODEL, D_MODEL, kCache[ctxLen]);
    matvecQ(xNorm, WV_Q, S_WV_Q, D_MODEL, D_MODEL, vCache[ctxLen]);

    ctxLen++;
    return;
  }

  for (uint8_t i = 1; i < CONTEXT_SIZE; i++) {
    ctxTokens[i - 1] = ctxTokens[i];
  }
  ctxTokens[CONTEXT_SIZE - 1] = tok;

  rebuildCache();
}

void forwardCurrentLogits(float* outLogits) {
  if (ctxLen == 0) return;

  uint8_t pos = ctxLen - 1;
  uint8_t tok = ctxTokens[pos];

  buildTokenWithPos(tok, pos, xVec);

  rmsNorm(xVec, RMS1_G_Q, S_RMS1_G_Q, xNorm);
  matvecQ(xNorm, WQ_Q, S_WQ_Q, D_MODEL, D_MODEL, qVec);

  float invSqrtD = 1.0f / sqrtf((float)D_MODEL);
  for (uint8_t j = 0; j < ctxLen; j++) {
    scores[j] = dotVec(qVec, kCache[j], D_MODEL) * invSqrtD;
  }
  softmax(scores, ctxLen);

  for (uint8_t d = 0; d < D_MODEL; d++) attVec[d] = 0.0f;
  for (uint8_t j = 0; j < ctxLen; j++) {
    float w = scores[j];
    for (uint8_t d = 0; d < D_MODEL; d++) {
      attVec[d] += w * vCache[j][d];
    }
  }

  matvecQ(attVec, WO_Q, S_WO_Q, D_MODEL, D_MODEL, proj);
  for (uint8_t d = 0; d < D_MODEL; d++) {
    xVec[d] += proj[d];
  }

  rmsNorm(xVec, RMS2_G_Q, S_RMS2_G_Q, xNorm);
  matvecQ(xNorm, W1_Q, S_W1_Q, D_MODEL, FF_DIM, ff1);
  for (uint8_t h = 0; h < FF_DIM; h++) {
    if (ff1[h] < 0.0f) ff1[h] = 0.0f;
  }

  matvecQ(ff1, W2_Q, S_W2_Q, FF_DIM, D_MODEL, ff2);
  for (uint8_t d = 0; d < D_MODEL; d++) {
    xVec[d] += ff2[d];
  }

  for (uint8_t v = 0; v < VOCAB_SIZE; v++) {
    float acc = 0.0f;
    for (uint8_t d = 0; d < D_MODEL; d++) {
      acc += xVec[d] * (float)readQ(LM_HEAD_Q, (uint16_t)d * VOCAB_SIZE + v);
    }
    float b = (float)readQ(LM_BIAS_Q, v) * S_LM_BIAS_Q;
    outLogits[v] = acc * S_LM_HEAD_Q + b;
  }
}

void applyRepetitionPenalty(float* l) {
  for (uint8_t i = 0; i < recentLen; i++) {
    uint8_t id = recentTokens[i];
    if (id >= VOCAB_SIZE) continue;

    if (l[id] > 0.0f) {
      l[id] /= REP_PENALTY;
    } else {
      l[id] *= REP_PENALTY;
    }
  }
}

uint8_t sampleTopK(float* l) {
  applyRepetitionPenalty(l);

  uint8_t topIdx[TOP_K];
  float topVal[TOP_K];
  for (uint8_t i = 0; i < TOP_K; i++) {
    topIdx[i] = 0;
    topVal[i] = -1e9f;
  }

  for (uint8_t v = 0; v < VOCAB_SIZE; v++) {
    float cur = l[v] / TEMPERATURE;

    int8_t insertAt = -1;
    for (uint8_t k = 0; k < TOP_K; k++) {
      if (cur > topVal[k]) {
        insertAt = (int8_t)k;
        break;
      }
    }
    if (insertAt < 0) continue;

    for (int8_t m = TOP_K - 1; m > insertAt; m--) {
      topVal[m] = topVal[m - 1];
      topIdx[m] = topIdx[m - 1];
    }
    topVal[insertAt] = cur;
    topIdx[insertAt] = v;
  }

  float maxV = topVal[0];
  float probs[TOP_K];
  float sum = 0.0f;
  for (uint8_t k = 0; k < TOP_K; k++) {
    probs[k] = expf(topVal[k] - maxV);
    sum += probs[k];
  }

  float r = ((float)random(1, 10000) / 10000.0f) * sum;
  float acc = 0.0f;
  for (uint8_t k = 0; k < TOP_K; k++) {
    acc += probs[k];
    if (r <= acc) return topIdx[k];
  }

  return topIdx[0];
}

void handlePrompt(char* line) {
  toLowerAscii(line);
  resetContext();
  clearRecent();

  for (uint8_t i = 0; line[i] != '\0'; i++) {
    uint8_t tok = charToId(line[i]);
    pushTokenToContext(tok);
    pushRecent(tok);
  }

  if (ctxLen == 0) {
    pushTokenToContext(0);
    pushRecent(0);
  }

  Serial.print(F("you> "));
  Serial.println(line);
  Serial.print(F("tiny-llm> "));

  for (uint8_t i = 0; i < MAX_GENERATE; i++) {
    forwardCurrentLogits(logits);
    uint8_t nextTok = sampleTopK(logits);
    char out = idToChar(nextTok);

    if (out == '\n') {
      Serial.println();
      return;
    }

    Serial.print(out);
    pushTokenToContext(nextTok);
    pushRecent(nextTok);
  }

  Serial.println();
}

void setup() {
  Serial.begin(115200);
  while (!Serial) {
    ;
  }

  randomSeed(analogRead(A0));

  Serial.println(F("Tiny Transformer LLM on Arduino UNO (improved)"));
  Serial.println(F("Type lowercase english text and press Enter."));
  Serial.println(F("Model: RMSNorm + KV-cache + top-k sampling"));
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
