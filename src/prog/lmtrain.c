/* Copyright (c) 2026 Gilad Odinak */

/* This program implements standalone decoder-only language-model trainer.
 *
 * The input and output layers are structured similarly to those in word2vec.c.
 *
 */
#include <stdio.h>
#include <stdlib.h>
#include <ctype.h>
#include <string.h>
#include <math.h>
#include <getopt.h>

#include "mem.h"
#include "float.h"
#include "etime.h"
#include "blascpu.h"
#include "array.h"
#include "random.h"
#include "textfile.h"
#include "vocab.h"
#include "activation.h"
#include "lmemb.h"
#include "transformer.h"
#include "smsftmax.h"
#include "layer.h"
#include "lm.h"
#include "lmio.h"

static const char* usage =
"Usage: lmtrain [options]\n"
"Options:\n"
"  -h                   Show this help message, then exit\n"
"  -b <batch_size>      Sequences (windows) per batch (default 16)\n"
"  -T <seq_len>         Sequence length / context window T (default 128)\n"
"  -d <model_dim>       Model dimension D (default 128)\n"
"  -H <heads>           Attention heads (D must divide by heads) (default 8)\n"
"  -L <layers>          Number of transformer layers (default 4)\n"
"  -f <ffn_dim>         FFN hidden dim (default 4*D)\n"
"  -e <num_epochs>      Number of epochs (default 8)\n"
"  -F <sample_frac>     Fraction of files to train on each epoch (def. 0.2)\n"
"  -n <neg_samples>     Negative samples per position (default 40)\n"
"  -r <learning_rate>   Starting learning rate (default 3e-4)\n"
"  -i <train_file>      File list (default data/news/selected_files.lst)\n"
"  -o <output_file>     Output model file (default lmtrain.model)\n"
"  -l <model_file>      Load a saved model and continue training\n"
"  -s <base>            Base name for per-epoch saves <base>.<epoch>.model\n"
"                       (default lmtrain)\n"
"  --rate-decay=<f>     Learning rate decay per epoch (default 0.9)\n"
"  --weight-decay=<f>   Weight decay (default 0.01)\n"
"  --dropout-rate=<f>   Sub-layer dropout rate (default 0.1)\n"
"  --vocab-size=<n>     Limit vocabulary size (including PAD)\n"
"  --vocab-coverage=<f> Vocabulary coverage fraction (default 0.99)\n"
"  --tokens=<list>      Tokenizer features, comma-separated (default none):\n"
"                         special - recognize <name> tokens (<bos> <sep> <eos>)\n"
"                         num     - map numbers to <num>\n"
"                         unk     - map unknown words to <unk>\n"
"                       The setting is stored in the model and reused by lmgen.\n"
"  --reset-at-bos       Confine attention within each <bos>..<eos> unit when\n"
"                       several are packed in one window (needs --tokens=special).\n"
"  --shuffle-batch      Reshuffle the order of the <bos>..<eos> units within\n"
"                       each file every epoch (needs --reset-at-bos).\n"
"  --head=<kind>        Output head: sampled (negative sampling, default) or\n"
"                       softmax (dense full-softmax cross-entropy).\n"
"  --data-dir=<dir>     Location of training data (default data/news/data)\n"
"  --valid-list=<file>  Separate validation file list. When given, the whole\n"
"                       -i list is used for training and validation runs on\n"
"                       these files instead of a held-out fraction.\n"
"  --valid-dir=<dir>    Location of the --valid-list files (default --data-dir)\n"
"  --validation-frac=<f>  Fraction of files held out for validation when\n"
"                         --valid-list is not given (default 0.01)\n"
"  --prompt=\"<prompt>\"  Seed prompt for text generation (default: none)\n"
"  --print-vocab        Print vocabulary and exit\n"
"  --cores=<list>       Specify cores for openblas use (def. 0,2,4,6)\n"
"  --answer-only        Score only tokens after the last <sep> in each\n"
"                       <bos>..<eos> unit (needs --tokens=special).\n"
"  --save-every=<N>     Save checkpoint every N epochs (default 10)\n"
;

/* Parse a comma-separated --tokens list into VOCAB_* feature flags.
 * Recognized: special, num (numbers), unk. Unknown names are reported.
 */
static int parse_token_feats(const char* s)
{
    int f = 0;
    char buf[128];
    snprintf(buf,sizeof(buf),"%s",s);
    for (char* t = strtok(buf,","); t != NULL; t = strtok(NULL,",")) {
        if      (!strcmp(t,"special") || !strcmp(t,"spec")) f |= VOCAB_SPECIAL;
        else if (!strcmp(t,"num") || !strcmp(t,"numbers"))  f |= VOCAB_NUM;
        else if (!strcmp(t,"unk"))                          f |= VOCAB_UNK;
        else fprintf(stderr,"lmtrain: unknown token feature '%s'\n",t);
    }
    return f;
}

static void shuffle_list(char** list, int cnt)
{
    if (cnt <= 1) return;
    for (int i = cnt - 1; i > 0; i--) {
        int j = (int) urand(0,i + 1);
        char* tmp = list[i]; list[i] = list[j]; list[j] = tmp;
    }
}

/* Reshuffle, in place, the order of the <bos>..(next <bos>) units packed in
 * fw[0..n). A unit runs from one <bos> to the token before the next <bos>;
 * ignore all tokens up to the first <bos>.
 */
static void shuffle_units(int* fw, int n, int bos_id)
{
    while (n > 0 && fw[0] != bos_id) {
        fw++;
        n--;
    }
    if (n <= 1)
        return;

    int* start = allocmem(n + 1,1,int);
    int u = 0;
    start[u++] = 0;
    for (int i = 1; i < n; i++)
        if (fw[i] == bos_id)
            start[u++] = i;
    if (u <= 1) { freemem(start); return; } /* 0 or 1 unit: nothing to do */
    start[u] = n;                           /* sentinel end of last unit */
    int nunits = u;

    /* Fisher-Yates permutation of the unit order. */
    int* order = allocmem(nunits,1,int);
    for (int i = 0; i < nunits; i++) order[i] = i;
    for (int i = nunits - 1; i > 0; i--) {
        int j = (int) urand(0,i + 1);
        int t = order[i]; order[i] = order[j]; order[j] = t;
    }

    /* Rebuild the stream in the shuffled unit order, then copy back. */
    int* scr = allocmem(n,1,int);
    int pos = 0;
    for (int k = 0; k < nunits; k++) {
        int uu = order[k];
        for (int i = start[uu]; i < start[uu + 1]; i++)
            scr[pos++] = fw[i];
    }
    for (int i = 0; i < n; i++) fw[i] = scr[i];

    freemem(scr); freemem(order); freemem(start);
}

/* Locate the unit that starts at base (a <bos>). An example runs from its <bos>
 * through its <eos>; any tokens between that <eos> and the next <bos> are not
 * part of it. Sets *uend to one past the unit's last placed token (the <eos> is
 * included; a unit with no <eos> ends at the next <bos> or end of stream), and
 * *nextpos to where the following unit begins (the next <bos>).
 */
static void unit_bounds(const int* fw, int n, int base, int bos_id, int eos_id,
                        int* uend, int* nextpos)
{
    int e = base + 1;
    while (e < n && fw[e] != eos_id && fw[e] != bos_id)
        e++;
    if (e < n && fw[e] == eos_id) {
        *uend = e + 1;                 /* include <eos> */
        int p = e + 1;
        while (p < n && fw[p] != bos_id)
            p++;                       /* ignore tokens up to the next <bos> */
        *nextpos = p;
    } else {
        *uend = e;                     /* no <eos>: up to next <bos> or end */
        *nextpos = e;
    }
}

/* Build an answer-only scoring mask over the packed token stream fw[0..n).
 * mask[src] = 1 iff the target fw[src+1] is an answer token, i.e. it lies
 * after the last <sep> of its <bos>..<eos> unit (through the unit's final
 * token, the <eos>). Units are delimited exactly as in training.
 */
static void compute_answer_mask(const int* fw, int n, int bos_id, int sep_id,
                                int eos_id, int* mask)
{
    for (int i = 0; i < n; i++)
        mask[i] = 0;
    int i = 0;
    while (i < n && fw[i] != bos_id)
        i++;
    while (i < n) {
        int uend, nextpos;
        unit_bounds(fw,n,i,bos_id,eos_id,&uend,&nextpos);
        int last_sep = -1;
        for (int t = i; t < uend; t++)
            if (fw[t] == sep_id)
                last_sep = t;
        if (last_sep >= 0) {
            /* src predicts fw[src+1]; answer targets are 
             * fw[last_sep+1 .. uend-1]
             */
            for (int src = last_sep; src <= uend - 2 && src <= n - 2; src++)
                mask[src] = 1;
        }
        i = nextpos;
    }
}

static LM* load_checkpoint(int argc, char** argv, char** load_file,
                           VOCAB** pvocab, LMPARAM* st,
                           char* optimizer, int* update_cnt,
                           float* learning_rate, float* lr_decay,
                           float* weight_decay, int* num_epochs,
                           int* start_epoch, float* sample_frac,
                           int* vocab_size, int* model_dim, int* heads,
                           int* seq_len, int* batch_size, int* layers,
                           int* ffn_dim, int* neg_samples, float* dropout)
{
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i],"-l")) {
            if (i + 1 < argc)
                *load_file = argv[i + 1];
            break;
        }
        if (!strncmp(argv[i],"-l",2) && argv[i][2] != '\0') {
            *load_file = argv[i] + 2;
            break;
        }
    }
    if (*load_file == NULL)
        return NULL;

    printf("Loading model from '%s' to continue training\n",*load_file);
    fflush(stdout);
    LM* m = load_lm(*load_file,pvocab,st);
    if (m == NULL) {
        fprintf(stderr,"Failed to load model from '%s'\n",*load_file);
        return NULL;
    }
    if (st->final) {
        fprintf(stderr,"Cannot continue from a final model '%s'\n",*load_file);
        lm_free(m);
        vocab_free(*pvocab);
        return NULL;
    }
    if ((*pvocab)->dist == NULL || (*pvocab)->dist_size <= 0) {
        fprintf(stderr,"Checkpoint '%s' has no sampling table\n",*load_file);
        lm_free(m);
        vocab_free(*pvocab);
        return NULL;
    }

    init_lrng(st->lrng_seed);
    *optimizer     = st->optimizer;
    *update_cnt    = st->update_cnt;
    *learning_rate = st->learning_rate;
    *lr_decay      = st->lr_decay;
    *weight_decay  = st->weight_decay;
    *num_epochs    = st->num_epochs;
    *start_epoch   = st->epoch + 1;
    *sample_frac   = st->sample_frac;

    *vocab_size = m->V;
    *model_dim = m->E;
    *seq_len = m->T;
    *batch_size = m->B;
    *layers = m->N;
    *neg_samples = m->n_neg;
    if (m->N > 0) {
        *heads = m->tr[0].transformer->mha->H;
        *ffn_dim = m->tr[0].transformer->Dff;
        if (m->tr[0].transformer && m->tr[0].transformer->dropout1)
            *dropout = m->tr[0].transformer->dropout1->rate;
        else
            *dropout = 0;
    }
    printf("Resuming at epoch %d of %d, lr %g, seed %d\n",
           *start_epoch,*num_epochs,*learning_rate,st->lrng_seed);
    fflush(stdout);
    return m;
}

/* Prints one validation progress line.
 *
 * Parameters:
 *   correct   - running count of correct top-1 predictions so far
 *   positions - running count of scored positions so far
 *   nll       - running summed negative log-likelihood so far
 *   fi        - index of the file just processed (0-based)
 *   nfiles    - total number of validation files
 *   val_start - wall-clock time when validation began
 */
static void print_validation_status(long long correct, long long positions,
                                    double nll, int fi, int nfiles,
                                    double val_start)
{
    int sec = (int) (current_time() - val_start);
    double t1 = positions ? 100.0 * correct / positions : 0.0;
    double pp = positions ? exp(nll / positions) : 0.0;
    char buf[128]; /* Larger than needed, to pacify gcc */
    snprintf(buf,sizeof(buf),
        "Validating: top-1 %4.1f%% perplexity %8.2f (%d/%d files) %d:%02d:%02d",
        t1,pp,fi + 1,nfiles,sec/3600,(sec/60)%60,sec%60);
    printf("\r%-79s\r",buf);
    fflush(stdout);
}

/* Runs a full-vocabulary validation pass over the given files.
 * For each valid position it computes logits over the whole vocabulary,
 * takes the argmax for true top-1 accuracy, and accumulates cross-entropy
 * (via log-softmax at the true target) for perplexity. Forward pass only;
 * no gradients, no weight updates. Returns via out_top1 and out_ppl.
 */
void validate(LM* m, const VOCAB* vocab, char** files, int nfiles,
              const char* data_dir, int vocab_size,
              int* file_words, int max_file_words,
              int answer_only, int sep_id, int* score_mask,
              double* out_top1, double* out_ppl)
{
    const int BT = m->BT;
    const int seq_len = m->T;
    const int batch_size = m->B;
    const int K = m->V;
    int eos_id = hashmap_str2inx(vocab->hmap,"<eos>",0);

    long long correct = 0;
    long long positions = 0;
    double nll = 0.0; /* Summed negative log-likelihood */

    double val_start = current_time();
    double last_report = val_start;

    for (int fi = 0; fi < nfiles; fi++) {
        int fwcnt = process_text_file(files[fi],data_dir,
                                      vocab->hmap,0,vocab_size,NULL,
                                      file_words,max_file_words,
                                      255,vocab->token_flags);
        if (fwcnt <= 1)
            continue;

        if (answer_only)
            compute_answer_mask(file_words,fwcnt,
                                m->bos_id,sep_id,eos_id,score_mask);

        int stride = seq_len;
        int pos = 0;
        if (m->bos_id > 0) /* ignore anything before the first <bos> */
            while (pos < fwcnt && file_words[pos] != m->bos_id)
                pos++;
        while (pos < fwcnt - 1) {
            for (int i = 0; i < BT; i++) {
                m->ids[i] = 0;
                m->pad_mask[i] = 0;
                ((fVec) m->labels)[i] = 0.0;
            }
            int filled = 0;
            if (m->bos_id > 0) {
                /* Pack whole <bos>..<eos> units, as in training, so a unit's
                 * context is never split across windows. */
                for (int b = 0; b < batch_size; b++) {
                    int used = 0;
                    while (pos < fwcnt) {
                        int base = pos;
                        int uend, nextpos;
                        unit_bounds(file_words,fwcnt,base,m->bos_id,
                                    eos_id,&uend,&nextpos);
                        int ulen = uend - base;
                        if (ulen > seq_len) {
                            pos = nextpos;
                            continue;
                        }
                        if (used + ulen > seq_len)
                            break;
                        for (int k = 0; k < ulen; k++) {
                            int src = base + k;
                            if (file_words[src] <= 0)
                                continue;
                            int row = b * seq_len + used + k;
                            m->ids[row] = file_words[src];
                            m->pad_mask[row] = 1;
                            if (src + 1 < uend)
                                if (!answer_only || score_mask[src])
                                    ((fVec) m->labels)[row] =
                                                   (float) file_words[src + 1];
                            filled++;
                        }
                        used += ulen;
                        pos = nextpos;
                    }
                    if (used == 0)
                        break;
                }
            } else {
                for (int b = 0; b < batch_size; b++) {
                    int base = pos + b * stride;
                    if (base >= fwcnt - 1)
                        break;
                    for (int t = 0; t < seq_len; t++) {
                        int src = base + t;
                        if (src >= fwcnt - 1)
                            break;
                        int row = b * seq_len + t;
                        if (file_words[src] > 0) {
                            m->ids[row] = file_words[src];
                            m->pad_mask[row] = 1;
                            if (!answer_only || score_mask[src])
                                ((fVec) m->labels)[row] =
                                               (float) file_words[src + 1];
                            filled++;
                        }
                    }
                }
            }
            if (filled == 0)
                break;
            if (m->bos_id <= 0)
                pos += batch_size * stride;

            fArr2D hhead = lm_forward(m,0);

            /* Full-vocabulary NLL and top-1 hits, reduced by the head */
            int hits = 0;
            nll += lm_head_eval(m,hhead,m->labels,BT,&hits);
            correct += hits;

            const float* labels = (const float*) m->labels;
            for (int row = 0; row < BT; row++) {
                int target = (int) labels[row];
                if (target > 0 && target < K)
                    positions++; /* PAD / OOV targets are not scored */
            }
            if (current_time() - last_report >= 0.1) {
                last_report = current_time();
                print_validation_status(
                                    correct,positions,nll,fi,nfiles,val_start);
            }
        }
    }
    print_validation_status(correct,positions,nll,nfiles - 1,nfiles,val_start);
    printf("\n");

    *out_top1 = positions ? 100.0 * correct / positions : 0.0;
    *out_ppl  = positions ? exp(nll / positions) : 0.0;
}



/* Prints one training progress line.
 *
 * Parameters:
 *   epoch         - current epoch number
 *   learning_rate - current learning rate
 *   ep_loss       - running summed loss this epoch
 *   ep_positions  - running count of scored positions this epoch
 *   fi            - index of the file just processed (0-based)
 *   act_num_files - total training files this epoch
 *   start_time    - wall-clock time when the epoch began
 */
static void print_training_status(int epoch, float learning_rate,
                                  double ep_loss, long long ep_positions,
                                  int fi, int act_num_files,
                                  double start_time)
{
    int sec = (int) elapsed_time(start_time);
    char buf[128]; /* Larger than needed, to pacify gcc */
    snprintf(buf,sizeof(buf),
        "Epoch %2d lr %8.6f loss %7.4f (file %d/%d) %d:%02d:%02d",
        epoch,learning_rate,
        ep_positions ? ep_loss/ep_positions : 0.0,
        fi + 1,act_num_files,sec/3600,(sec/60)%60,sec%60);
    printf("\r%-79s\r",buf);
    fflush(stdout);
}

int main(int argc, char** argv)
{
    int   batch_size     = 16;
    int   seq_len        = 128;
    int   model_dim      = 128;
    int   heads          = 8;
    int   layers         = 4;
    int   ffn_dim        = 0; /* 0 -> 4*model_dim */
    int   num_epochs     = 8;
    float sample_frac    = 0.2;
    float validation_frac = 0.01;
    int   neg_samples    = 40;
    float learning_rate  = 3e-4;

    char* tr_file        = "data/news/selected_files.lst";
    char* output_file    = "lmtrain.model";
    char* load_file      = NULL;
    char* save_base      = "lmtrain";

    float lr_decay       = 0.9;
    float weight_decay   = 0.01;
    float dropout        = 0.1;
    int   vocab_size     = 0; /* 0 -> from coverage */
    float vocab_coverage = 0.99;
    char* data_dir       = "data/news/data";
    char* valid_dir      = NULL; /* --valid-dir: dir for validation files   */
    char* valid_file     = NULL; /* --valid-list: separate validation list  */
    char* prompt         = NULL; /* --prompt; generate text after each epoch */
    int   print_vocab    = 0;
    int   tok_feat_flags = 0; /* VOCAB_SPECIAL|VOCAB_NUM|VOCAB_UNK from --tokens */
    int   reset_at_bos   = 0; /* 1 -> intra-document attention masking */
    int   shuffle_batch  = 0; /* 1 -> reshuffle packed units within a file   */
    char  head_type      = 's'; /* output head: (s)ampled or (d)ense softmax */
    int   save_every     = 10;
    int   answer_only    = 0; /* 1 -> score only tokens after the last <sep> */
    char* blas_cores     = "0,2,4,6";

    char optimizer       = 'a'; /* AdamW for the transformer stack */
    const int max_vocab  =    10000000; /* Can be represented in a float */
    const int max_file_words = 1000000;

    VOCAB* vocab = NULL;
    LM* m = NULL;
    LMPARAM st;
    int update_cnt = 0;
    int start_epoch = 1;

    /* If '-l' option specified load saved training checkpoint.
     * Note that load_checkpoint handles the -l command line argument
     * and updates load_file with a pointer to the file name if specified.
     */
    m = load_checkpoint(argc,argv,&load_file,&vocab,&st,
                        &optimizer,&update_cnt,&learning_rate,&lr_decay,
                        &weight_decay,&num_epochs,&start_epoch,&sample_frac,
                        &vocab_size,&model_dim,&heads,&seq_len,&batch_size,
                        &layers,&ffn_dim,&neg_samples,&dropout);
    if (load_file != NULL && m == NULL)
        return -1;

    int opt;
    while ((opt = getopt(argc,argv,"b:T:d:H:L:f:e:F:n:r:i:o:l:s:-:h")) != -1) {
        switch (opt) {
            case 'b': if (m == NULL) batch_size = atoi(optarg); break;
            case 'T': if (m == NULL) seq_len = atoi(optarg); break;
            case 'd': if (m == NULL) model_dim = atoi(optarg); break;
            case 'H': if (m == NULL) heads = atoi(optarg); break;
            case 'L': if (m == NULL) layers = atoi(optarg); break;
            case 'f': if (m == NULL) ffn_dim = atoi(optarg); break;
            case 'e': num_epochs  = atoi(optarg); break;
            case 'F': sample_frac = atof(optarg); break;
            case 'n': if (m == NULL) neg_samples = atoi(optarg); break;
            case 'r': learning_rate = atof(optarg); break;
            case 'i': tr_file     = optarg; break;
            case 'o': output_file = optarg; break;
            case 'l': load_file   = optarg; break;
            case 's': save_base   = optarg; break;
            case '-':
                if      (!strncmp(optarg,"rate-decay=",11))      lr_decay = atof(optarg + 11);
                else if (!strncmp(optarg,"weight-decay=",13))    weight_decay = atof(optarg + 13);
                else if (!strncmp(optarg,"dropout-rate=",13))    { if (m == NULL) dropout = atof(optarg + 13); }
                else if (!strncmp(optarg,"vocab-size=",11))      { if (m == NULL) vocab_size = atoi(optarg + 11); }
                else if (!strncmp(optarg,"vocab-coverage=",15))  { if (m == NULL) vocab_coverage = atof(optarg + 15); }
                else if (!strncmp(optarg,"tokens=",7))           { if (m == NULL) tok_feat_flags = parse_token_feats(optarg + 7); }
                else if (!strncmp(optarg,"head=",5))             { if (m == NULL) head_type = (!strcmp(optarg + 5,"softmax")) ? 'd' : 's'; }
                else if (!strncmp(optarg,"reset-at-bos",12))     reset_at_bos = 1;
                else if (!strncmp(optarg,"shuffle-batch",13))    shuffle_batch = 1;
                else if (!strncmp(optarg,"save-every=",11))      save_every=atoi(optarg + 11);
                else if (!strncmp(optarg,"answer-only",11))      answer_only = 1;
                else if (!strncmp(optarg,"data-dir=",9))         data_dir = optarg + 9;
                else if (!strncmp(optarg,"valid-dir=",10))       valid_dir = optarg + 10;
                else if (!strncmp(optarg,"valid-list=",11))      valid_file = optarg + 11;
                else if (!strncmp(optarg,"prompt=",7))           prompt = optarg + 7;
                else if (!strncmp(optarg,"validation-frac=",16)) validation_frac = atof(optarg + 16);
                else if (!strncmp(optarg,"print-vocab",11))      print_vocab = 1;
                else if (!strncmp(optarg,"cores=",6))            blas_cores = (optarg + 6);
                else goto opterr;
            break;
            case 'h': printf("%s",usage); exit(0);
            default:
            opterr:
                if (opt != '-')
                    fprintf(stderr,"lmtrain: Invalid option: -- '%s'\n",optarg);
                fprintf(stderr,"%s",usage);
                return -1;
        }
    }

    if (save_every < 1) {
        fprintf(stderr,"lmtrain: invalid save-every: %d\n",save_every);
        return -1;
    }
    if (model_dim % heads != 0) {
        fprintf(stderr,"lmtrain: model_dim %d must be divisible by heads %d\n",
                model_dim,heads);
        return -1;
    }
    if (ffn_dim <= 0)
        ffn_dim = 4 * model_dim;

    if (sample_frac <= 0 || sample_frac > 1.0) {
        fprintf(stderr,"lmtrain: invalid sample_frac %g\n",sample_frac);
        return -1;
    }

    if (validation_frac < 0 || validation_frac >= 1.0) {
        fprintf(stderr,"lmtrain: invalid validation_frac %g\n",validation_frac);
        return -1;
    }

    if (neg_samples < 1) {
        fprintf(stderr,"lmtrain: invalid neg_samples %d\n",neg_samples);
        return -1;
    }

    if (m != NULL && start_epoch > num_epochs)
        printf("Model already trained %d epochs; nothing to do.\n",num_epochs);

    char *p = blas_cores;
    int cores[256];
    int core_cnt = 0;
    while (*p != '\0' && core_cnt < (int)(sizeof(cores)/sizeof(cores[0]))) {
        cores[core_cnt++] = strtol(p, &p, 10);
        if (*p == ',') p++;
    }
    openblas_use_cpus(cores,core_cnt);

    float initial_lr = learning_rate;

    printf("\nDecoder-only LM trainer\n");
    printf("D=%d heads=%d layers=%d ffn=%d T=%d batch=%d\n",
           model_dim,heads,layers,ffn_dim,seq_len,batch_size);
    printf("epochs=%d lr=%g rd=%g wd=%g dropout=%g neg=%d\n",
           num_epochs,initial_lr,lr_decay,weight_decay,dropout,neg_samples);
    if (load_file == NULL)
        printf("tokens: special=%d num=%d unk=%d\n",
               (tok_feat_flags & VOCAB_SPECIAL) != 0,
               (tok_feat_flags & VOCAB_NUM) != 0,
               (tok_feat_flags & VOCAB_UNK) != 0);
    fflush(stdout);

    int num_files = 0;
    char** file_list = read_text_file_list(tr_file,data_dir,&num_files);
    if (file_list == NULL || num_files == 0) {
        fprintf(stderr,"Failed to read data files list from '%s'\n",tr_file);
        return -1;
    }

    shuffle_list(file_list,num_files);

    /* Validation files come from either a separate --valid-list (all -i files
     * are then used for training) or a held-out fraction of the -i list. A
     * separate list is loaded from --valid-dir (default --data-dir) and must
     * be freed on exit; the fractional slice points into file_list. */
    const char* valid_data_dir = (valid_dir != NULL) ? valid_dir : data_dir;
    char** valid_own  = NULL; /* separately allocated list (needs freeing)   */
    int    num_valid  = 0;
    int    num_train  = 0;
    char** valid_list = NULL;

    if (valid_file != NULL) {
        valid_own = read_text_file_list(valid_file,valid_data_dir,&num_valid);
        if (valid_own == NULL || num_valid == 0) {
            fprintf(stderr,"Failed to read validation files list from '%s'\n",
                    valid_file);
            free_text_file_list(file_list,num_files);
            return -1;
        }
        num_train  = num_files;
        valid_list = valid_own;
    } else {
        num_valid = (int) (num_files * validation_frac);
        if (num_valid == 0 && validation_frac > 0 && num_files > 1)
            num_valid = 1; /* round up so a nonzero fraction holds out a file */
        num_train  = num_files - num_valid;
        valid_list = file_list + num_train;
        if (num_train < 1) {
            fprintf(stderr,
                    "lmtrain: validation_frac %g leaves no training files\n",
                    validation_frac);
            free_text_file_list(file_list,num_files);
            return -1;
        }
    }
    printf("Split: %d training files, %d validation files\n",
           num_train,num_valid);
    fflush(stdout);

    if (load_file == NULL) {
        printf("Creating vocabulary from dataset\n");
        fflush(stdout);
        vocab = vocab_build(file_list,num_files,data_dir,
                            vocab_size,vocab_coverage,max_vocab,
                            VOCAB_FREQ | VOCAB_DIST | VOCAB_VERBOSE
                                | tok_feat_flags,255,NULL);
        if (vocab == NULL) {
            fprintf(stderr,"Failed to create vocabulary\n");
            free_text_file_list(file_list,num_files);
            if (valid_own != NULL) free_text_file_list(valid_own,num_valid);
            return -1;
        }
        vocab_size = vocab->size;
        vocab_coverage = vocab->coverage;

        if (print_vocab) {
            printf("index frequency word\n");
            for (int i = 0; i < vocab_size; i++)
                printf("%5d %9.7f %-16s\n",
                       i,vocab_freq(vocab,i),vocab_word(vocab,i));
            vocab_free(vocab);
            free_text_file_list(file_list,num_files);
            if (valid_own != NULL) free_text_file_list(valid_own,num_valid);
            return 0;
        }

        m = lm_create(vocab_size,model_dim,heads,seq_len,batch_size,
                      layers,ffn_dim,neg_samples,dropout,optimizer,head_type);
        lm_head_set_dist(m,vocab->dist,vocab->dist_size);

        st.optimizer    = optimizer;
        st.lr_decay     = lr_decay;
        st.weight_decay = weight_decay;
        st.num_epochs   = num_epochs;
    }

    /* Reset-at-bos: confine attention within each packed <bos>..<eos> unit.
     * The setting is stored in the model (st.reset_at_bos), so a resumed run
     * keeps it even without the flag; the command-line --reset-at-bos can also
     * turn it on. The <bos> id is derived from the vocabulary each run.
     */
    int bos_id = hashmap_str2inx(vocab->hmap,"<bos>",0);
    int sep_id = hashmap_str2inx(vocab->hmap,"<sep>",0);
    int eos_id = hashmap_str2inx(vocab->hmap,"<eos>",0);
    int use_reset = reset_at_bos || (load_file != NULL && st.reset_at_bos);
    if (use_reset) {
        if (bos_id <= 0 || eos_id <= 0) {
            fprintf(stderr,"lmtrain: Reset-at-bos specified, but <bos> and/or <eos> not present in vocab.\n");
            return -1;
        }
        m->bos_id = bos_id;
        printf("Attention confined within <bos>...<eos>\n");
    } else
        m->bos_id = 0;
    st.reset_at_bos = (m->bos_id > 0); /* persisted with every checkpoint */

    /* Shuffle-batch: reorder the packed <bos>..<eos> units within each file
     * every epoch. Stored in the model (st.shuffle_batch) and restored on
     * resume, like reset-at-bos. It only makes sense alongside reset-at-bos
     * (units share a window and must stay attention-isolated), so it is
     * gated on m->bos_id > 0 and ignored otherwise.
     */
    int use_shuffle = shuffle_batch || (load_file != NULL && st.shuffle_batch);
    if (use_shuffle) {
        if (m->bos_id <= 0) {
            fprintf(stderr,"lmtrain: shuffle-batch needs reset-at-bos\n");
            return -1;
        }
        printf("Packed units are reshuffled within each file every epoch\n");
    }
    st.shuffle_batch = use_shuffle ? 1 : 0;

    if (answer_only) {
        if (m->bos_id <= 0 || sep_id <= 0) {
            fprintf(stderr,"lmtrain: Answer-only one or more of <bos>,<sep>,<eos> not in vocab\n");
            return -1;
        }
        printf("Scoring answer tokens only (after the last <sep>)\n");
    }

    int* file_words = allocmem(1,max_file_words,int);
    int* score_mask = allocmem(1,max_file_words,int);
    const int BT = m->BT;

    int max_prompt_tokens = 8;
    int prompt_tokens[max_prompt_tokens];
    int prompt_token_count = 0;
    if (prompt != NULL) {
        prompt_token_count = vocab_tokenize(vocab,prompt,
                                            prompt_tokens,max_prompt_tokens);
        if (prompt_token_count <= 0) {
            fprintf(stderr,"Seed prompt has no in-vocabulary tokens - exiting\n");
            lm_free(m);
            vocab_free(vocab);
            free_text_file_list(file_list,num_files);
            if (valid_own != NULL) free_text_file_list(valid_own,num_valid);
            return 1;
        }
    }
    
    if (sample_frac < 1.0)
        printf("Training (sampling %d of %d training files each epoch)\n",
               (int) (sample_frac * num_train),num_train);
    else
        printf("Training\n");
    printf("\n\n");
    fflush(stdout);

    /* Count units too long to fit a window; they are skipped during training.
     * Unit lengths do not change between epochs, so report the count once.
     */
    if (m->bos_id > 0) {
        int too_long = 0;
        for (int fi = 0; fi < num_train; fi++) {
            int fwcnt = process_text_file(file_list[fi],data_dir,
                                          vocab->hmap,0,vocab_size,NULL,
                                          file_words,max_file_words,
                                          255,vocab->token_flags);
            int p = 0;
            while (p < fwcnt && file_words[p] != m->bos_id)
                p++; /* ignore anything before the first <bos> */
            while (p < fwcnt) {
                int uend, nextp;
                unit_bounds(file_words,fwcnt,p,m->bos_id,eos_id,&uend,&nextp);
                if (uend - p > seq_len)
                    too_long++;
                p = nextp;
            }
        }
        if (too_long > 0)
            printf("Skipping %d example(s) longer than T=%d tokens\n",too_long,seq_len);
        fflush(stdout);
    }

    double start_time = current_time();

    int epoch;
    for (epoch = start_epoch; epoch <= num_epochs; epoch++) {
        shuffle_list(file_list,num_train);
        float ep_loss = 0;
        long long ep_positions = 0;
        long long ep_correct = 0;
        /* Use a fraction of the dataset each epoch. Inspired by
         * RS2: Okanovic et al. https://arxiv.org/pdf/2305.18424
         */
        int act_num_files = (int) (num_train * sample_frac);
        if (act_num_files < 1)
            act_num_files = 1;
        double last_report = current_time();
        for (int fi = 0; fi < act_num_files; fi++) {
            int fwcnt = process_text_file(file_list[fi],data_dir,
                                          vocab->hmap,0,vocab_size,NULL,
                                          file_words,max_file_words,
                                          255,vocab->token_flags);
            if (fwcnt <= 1)
                continue;

            /* Reorder the packed units within this file (reset-at-bos keeps
             * them attention-isolated, so a different packing order each epoch
             * is safe and varies which units share a window).
             */
            if (use_shuffle && m->bos_id > 0)
                shuffle_units(file_words,fwcnt,m->bos_id);

            if (answer_only)
                compute_answer_mask(file_words,fwcnt,m->bos_id,sep_id,
                                    eos_id,score_mask);

            /* Fill each batch with next-token training targets.
             *
             * With reset-at-bos (bos_id set) every packed <bos>..<eos> unit is
             * an independent example, so each row is filled by packing WHOLE
             * units; a unit longer than seq_len cannot fit and is skipped.
             * Without reset-at-bos (plain LM) a sliding window of stride T is used.
             */
            int stride = seq_len;
            int pos = 0;
            if (m->bos_id > 0) /* ignore anything before the first <bos> */
                while (pos < fwcnt && file_words[pos] != m->bos_id)
                    pos++;
            while (pos < fwcnt - 1) {
                for (int i = 0; i < BT; i++) {
                    m->ids[i] = 0;
                    m->pad_mask[i] = 0;
                    ((float*) m->labels)[i] = 0.0;
                }
                int filled = 0;
                int scored = 0;
                if (m->bos_id > 0) {
                    /* Pack whole <bos>..<eos> units into each row. */
                    for (int b = 0; b < batch_size; b++) {
                        int used = 0;
                        while (pos < fwcnt) {
                            int base = pos;
                            int uend, nextpos;
                            unit_bounds(file_words,fwcnt,base,m->bos_id,
                                        eos_id,&uend,&nextpos);
                            int ulen = uend - base;
                            if (ulen > seq_len) { /* too long to ever fit */
                                pos = nextpos;
                                continue;
                            }
                            if (used + ulen > seq_len) /* no room: next row */
                                break;
                            for (int k = 0; k < ulen; k++) {
                                int src = base + k;
                                if (file_words[src] <= 0)
                                    continue;
                                int row = b * seq_len + used + k;
                                m->ids[row] = file_words[src];
                                m->pad_mask[row] = 1;
                                /* Target only within the same unit: do not
                                 * predict the next unit's <bos> after <eos>.
                                 */
                                if (src + 1 < uend) {
                                    if (!answer_only || score_mask[src]) {
                                        int target = file_words[src + 1];
                                        if (target > 0 && target < vocab_size) {
                                            ((float*) m->labels)[row] =
                                                             (float) target;
                                            scored++;
                                        }
                                    }
                                }
                                filled++;
                            }
                            used += ulen;
                            pos = nextpos;
                        }
                        if (used == 0) /* no more units to place */
                            break;
                    }
                } else {
                    /* Plain LM: sliding window of stride T. */
                    for (int b = 0; b < batch_size; b++) {
                        int base = pos + b * stride;
                        if (base >= fwcnt - 1) break;
                        for (int t = 0; t < seq_len; t++) {
                            int src = base + t;
                            if (src >= fwcnt - 1)
                                break; /* Need src+1 target */
                            int row = b * seq_len + t;
                            /* Skip OOV source positions and count only valid
                             * training targets. No <unk> token exists; OOV
                             * is represented as PAD.
                             */
                            if (file_words[src] > 0) {
                                m->ids[row] = file_words[src];
                                m->pad_mask[row] = 1;
                                if (!answer_only || score_mask[src]) {
                                    int target = file_words[src + 1];
                                    if (target > 0 && target < vocab_size) {
                                        ((float*) m->labels)[row] =
                                                             (float) target;
                                        scored++;
                                    }
                                }
                                filled++;
                            }
                        }
                    }
                }
                if (filled == 0)
                    break;
                if (m->bos_id <= 0)
                    pos += batch_size * stride;
                if (scored == 0)
                    continue; /* Do not update weights if no valid targets */

                fArr2D hhead = lm_forward(m,1);

                /* Loss + dh into m->dtop, sparse gWo into gHead[0]. */
                int correct = 0;
                float loss = lm_head_loss(m,hhead,m->labels,BT,&correct);

                lm_backward(m);

                update_cnt++;
                lm_update(m,optimizer,learning_rate,weight_decay,update_cnt);

                ep_loss += loss; ep_positions += scored; ep_correct += correct;

                if (current_time() - last_report >= 0.1) {
                    last_report = current_time();
                    print_training_status(epoch,learning_rate,
                                          ep_loss,ep_positions,
                                          fi,act_num_files,start_time);
                }
            }
        }
        print_training_status(epoch,learning_rate,
                              ep_loss,ep_positions,
                              act_num_files - 1,act_num_files,start_time);
        printf("\n");
        if (num_valid > 0) {
            printf("Validating...");
            fflush(stdout);
            double val_top1 = 0.0, val_ppl = 0.0;
            validate(m,vocab,valid_list,num_valid,valid_data_dir,vocab_size,
                     file_words,max_file_words,answer_only,sep_id,score_mask,
                     &val_top1,&val_ppl);
        }

        if (prompt_token_count > 0) {
            /* Per-epoch preview: continue the fixed --prompt. */
            char output[1024];
            lm_generate(m,vocab->hmap,prompt_tokens,prompt_token_count,
                        20,output,sizeof(output),0.8,40,3.7,32,NULL);
            /* lm_generate returns the continuation only; print the prompt first */
            for (int i = 0; i < prompt_token_count; i++)
                printf("%s%s",i ? " " : "",vocab_word(vocab,prompt_tokens[i]));
            printf("%s%s\n",output[0] ? " " : "",output);
        }
        fflush(stdout);

        learning_rate *= lr_decay;
        if (epoch % save_every == 0) {
            st.optimizer     = optimizer;
            st.update_cnt    = update_cnt;
            st.epoch         = epoch; /* Number of epochs completed */
            st.num_epochs    = num_epochs;
            st.sample_frac   = sample_frac;
            st.learning_rate = learning_rate;
            st.lr_decay      = lr_decay;
            st.weight_decay  = weight_decay;
            st.lrng_seed     = get_lrng_seed();
            char fname[1024];
            snprintf(fname,sizeof fname,"%s.%d.model",save_base,epoch);
            if (store_lm(fname,m,0,vocab,&st))
                printf("Saved checkpoint '%s'\n",fname);
            else
                fprintf(stderr,"Failed to save checkpoint '%s'\n",fname);
            fflush(stdout);
        }
    }
    {
        st.optimizer     = optimizer;
        st.update_cnt    = update_cnt;
        st.epoch         = epoch - 1; /* Number of epochs completed */
        st.num_epochs    = num_epochs;
        st.sample_frac   = sample_frac;
        st.learning_rate = learning_rate;
        st.lr_decay      = lr_decay;
        st.weight_decay  = weight_decay;
        st.lrng_seed     = get_lrng_seed();
        if (store_lm(output_file,m,0,vocab,&st))
            printf("Saved final model '%s'\n",output_file);
        else
            fprintf(stderr,"Failed to save final model '%s'\n",output_file);
    }
    printf("\nTraining complete\n");

    lm_free(m);
    vocab_free(vocab);
    freemem(file_words);
    freemem(score_mask);
    free_text_file_list(file_list,num_files);
    if (valid_own != NULL)
        free_text_file_list(valid_own,num_valid);
    return 0;
}
