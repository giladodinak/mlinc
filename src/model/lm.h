/* Copyright (c) 2026 Gilad Odinak */
/* Decoder-only language model data structure and functions */
#ifndef LM_H
#define LM_H
#include "arraytypes.h"
#include "hash.h"
#include "lmemb.h"
#include "layer.h"
#include "dense.h"
#include "smsftmax.h"

typedef struct lm_s {
    int V;              /* Vocabulary size                        */
    int E;              /* Enbedding dimension (=model dimension) */
    int T;              /* Sequence length                        */
    int B;              /* Batch size (number of sequences)       */
    int N;              /* Number of transformer layers           */
    int BT;             /* B * T                                  */
    int n_neg;
    int bos_id;         /* <bos> token id for reset-at-bos        */
    LMEMB* emb;
    LAYER* tr;          /* N transformer LAYERs                   */
    char head_type;     /* (s)ampled-softmax (d)ense full-softmax */
    SMSFTMAX* head;     /* Output head when head_type == 's'      */
    fArr2D* gHead;      /* Output gradients [1] of [K][E]         */
    LAYER hlayer;       /* Dense output (head_type 'd')           */
    fArr2D dhead_dy;    /* [BT][V] Dense gradients (head_type 'd')*/

    /* Activations between layers:
     * acts[0] = emb output, acts[k+1] = out * of transformer k.
     * Each is [BT][E]. acts[N] is the head input.
     */
    fArr2D* acts;       /* N+1 buffers                            */
    /* gradient buffers flowing back down the stack, [BT][E] each */
    fArr2D dtop;        /* grad at head input (dh from smsftmax)  */
    fArr2D dcur;        /* scratch grad passed between layers     */
    fArr2D dnext;

    iVec pad_mask;      /* [BT]  1 real / 0 pad                   */
    iVec seg_mask;      /* [BT]  segment id per position          */
    fArr2D labels;      /* [BT][1] next-token targets (as floats) */
    iVec ids;           /* [BT]  input token ids                  */
    void* devstat;      /* Additional implementation state        */
} LM;

LM* lm_create(int vocab, int model_dim, int heads, int seq_len,
              int batch, int layers, int ffn_dim, int n_neg,
              float dropout, char optimizer, char head_type);

void lm_free(LM* m);

fArr2D lm_forward(LM* m, int training);

void lm_backward(LM* m);

void  lm_head_set_dist(LM* m, int* dist_table, int dist_table_size);

float lm_head_loss(LM* m, const fArr2D h, const fArr2D labels,
                   int cnt, int* correct);

float lm_head_eval(LM* m, const fArr2D h, const fArr2D labels,
                   int cnt, int* correct);

void  lm_head_logits(LM* m, const fArr2D h, fArr2D logits, int cnt);

void lm_update(LM* m, char optimizer, float lr, float wd, int update_cnt);

int lm_generate(LM* m, HASHMAP* hmap,
                const int* seed, int seedlen,
                int steps, char *buffer, int buflen,
                float temperature, int top_k,
                float rep_penalty, int rep_win_len, float* reject_prob);

#endif
