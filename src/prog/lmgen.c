/* Copyright (c) 2026 Gilad Odinak */

/* lmgen - load a trained decoder-only LM and generate text.
 *
 * Loads a model saved by lmtrain, accepts a prompt plus the tunable
 * lm_generate() parameters, generates a continuation, and prints it.
 *
 * Usage forms:
 *   lmgen [options] <prompt words...>   one-shot: continue the prompt, exit
 *   lmgen [options]                     interactive: read prompts until ^D
 *   lmgen [options] --test-list=<file>  generate answers for QA examples
 *   lmgen [options] --test-only --valid-list=<file>  teacher-forced evaluation
 *
 * All options precede the prompt. Everything after the last option is the
 * prompt (joined with single spaces). If no prompt is given, lmgen enters
 * interactive mode: it reads a line, prints the continuation, and waits for
 * the next line, until end-of-input (^D), at which point it prints "Bye".
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <getopt.h>
#include <limits.h>

#include "mem.h"
#include "float.h"
#include "etime.h"
#include "blascpu.h"
#include "array.h"
#include "random.h"
#include "hash.h"
#include "vocab.h"
#include "textfile.h"
#include "activation.h"
#include "lmemb.h"
#include "transformer.h"
#include "smsftmax.h"
#include "layer.h"
#include "lm.h"
#include "lmio.h"

static const char* usage =
"Usage: lmgen [options] [prompt words...]\n"
"Loads a trained model and generates a continuation of the prompt.\n"
"With no prompt, enters interactive mode (^D to quit).\n"
"All options must precede the prompt.\n"
"Options:\n"
"  -h                     Show this help message, then exit\n"
"  -l <model_file>        Model to load (default lmtrain.model)\n"
"  --model=<file>\n"
"  -n <int>               Max new tokens to generate (default 20)\n"
"  --max-tokens=<int>\n"
"  -t <float>             Sampling temperature (default 0.8)\n"
"  --temperature=<float>\n"
"  -k <int>               Top-k sampling cutoff (default 40)\n"
"  --top-k=<int>\n"
"  -w <int>               Repetition-penalty window size (default 32)\n"
"  --repeat-window=<int>\n"
"  -p <float>             Repetition penalty (default 3.7)\n"
"  --repeat-penalty=<float>\n"
"  -s <int>               RNG seed for reproducible sampling (default: clock)\n"
"  --seed=<int>\n"
"  -c <list>              Cores for openblas use (default 0,2,4,6)\n"
"  --cores=<list>\n"
"  --answer-only          Score answers only; wrap prompts in <bos> ... <sep>\n"
"                         Implies --reset-at-bos for evaluation\n"
"  --reset-at-bos         Evaluate whole BOS/EOS units\n"
"  --test-list=<file>     List of test files (default mode: QA generation)\n"
"  --valid-list=<file>    List of evaluation files (default mode: token scoring)\n"
"  --data-dir=<dir>       Directory of data files (default .)\n"
"  --valid-dir=<dir>      Override directory for --valid-list\n"
"  --test-only            Teacher-forced top-1 accuracy and perplexity\n"
"  --test-generate        Generate QA answers and compare with references\n"
"                         Default for QA tests: greedy, no repetition penalty\n"
;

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

/* Runs a full-vocabulary validation pass over the given files.
 * For each valid position it computes logits over the whole vocabulary,
 * takes the argmax for true top-1 accuracy, and accumulates cross-entropy
 * (via log-softmax at the true target) for perplexity. Forward pass only;
 * no gradients, no weight updates. Returns via out_top1 and out_ppl.
 */
static int validate(LM* m, const VOCAB* vocab, char** files, int nfiles,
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

    long long too_long = 0;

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
                            too_long++;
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
                            if (src + 1 < uend && (!answer_only || score_mask[src]))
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
            if (m->bos_id <= 0)
                pos += batch_size * stride;
            if (filled == 0)
                continue;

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
        }
    }
    printf("Scored %lld token(s); skipped %lld oversized unit(s)\n",
           positions,too_long);
    if (positions == 0)
        fprintf(stderr,"lmgen: no valid evaluation targets\n");

    *out_top1 = positions ? 100.0 * correct / positions : 0.0;
    *out_ppl  = positions ? exp(nll / positions) : 0.0;
    return positions > 0 ? 0 : -1;
}



/* Size the output for the longest vocabulary token, not an estimated average. */
static int output_size(const VOCAB* vocab, int steps)
{
    size_t longest = 0;
    for (int i = 0; i < vocab->size; i++) {
        const char* word = vocab_word(vocab,i);
        if (word != NULL && strlen(word) > longest)
            longest = strlen(word);
    }
    if (steps <= 0 || longest >= INT_MAX ||
            (size_t) steps > (INT_MAX - 1) / (longest + 1))
        return 0;
    return (int) ((size_t) steps * (longest + 1) + 1);
}

static void print_tokens(const VOCAB* vocab, const int* tokens, int n)
{
    for (int i = 0; i < n; i++) {
        const char* word = tokens[i] > 0 && tokens[i] < vocab->size
                         ? vocab_word(vocab,tokens[i]) : "<oov>";
        printf("%s%s",i ? " " : "",word);
    }
}

/* Normalize an interactive or command-line question at the token level.
 * Keep an existing context/question separator and only add missing endpoints.
 * Tokenize one extra token so overlong prompts are rejected, not truncated.
 */
static int prompt_tokens(const VOCAB* vocab, const char* prompt, int* seed,
                         int T, int answer_only, int bos_id, int sep_id,
                         int eos_id)
{
    int n = vocab_tokenize(vocab,prompt,seed,T + 1);
    if (n <= 0)
        return 0;
    if (n > T) goto too_long;
    if (answer_only) {
        if (seed[n - 1] == eos_id)
            n--; /* a trailing EOS is replaced by the answer separator */
        if (n <= 0)
            return 0;
        if (seed[0] != bos_id) {
            if (n >= T) goto too_long;
            memmove(seed + 1,seed,(size_t) n * sizeof(int));
            seed[0] = bos_id;
            n++;
        }
        if (seed[n - 1] != sep_id) {
            if (n >= T) goto too_long;
            seed[n++] = sep_id;
        }
        for (int i = 1; i < n; i++) {
            if (seed[i] == bos_id || seed[i] == eos_id) {
                fprintf(stderr,"lmgen: prompt must contain a single QA unit\n");
                return 0;
            }
        }
        if (n <= 2)
            return 0;
    }
    if (n >= T) goto too_long;
    return n;

too_long:
    fprintf(stderr,"lmgen: prompt leaves no room for generation (T=%d)\n",T);
    return 0;
}

/* Generate a continuation for the given seed tokens and print it. */
static int generate_and_print(LM* m, const VOCAB* vocab,
                              const int* seed, int n,
                              int max_new, float temperature, int top_k,
                              int repeat_window, float repeat_penalty)
{
    if (n <= 0 || n >= m->T) {
        fprintf(stderr,"No usable prompt or no room to generate\n");
        return -1;
    }
    int steps = max_new < m->T - n ? max_new : m->T - n;
    int out_size = output_size(vocab,steps);
    if (out_size <= 0) {
        fprintf(stderr,"lmgen: invalid output buffer size\n");
        return -1;
    }
    char* out = allocmem(1,out_size,char);
    int generated = lm_generate(m,vocab->hmap,seed,n,steps,out,out_size,
                                temperature,top_k,repeat_penalty,repeat_window,NULL);
    if (generated < 0) {
        fprintf(stderr,"lmgen: generation failed\n");
        freemem(out);
        return -1;
    }
    print_tokens(vocab,seed,n);
    printf("%s%s\n",out[0] ? " " : "",out);
    fflush(stdout);
    freemem(out);
    return 0;
}

/* Compare the generated canonical token strings with the reference ids.
 * Do not retokenize output or treat an unknown reference as a match.
 */
static int answer_matches(const VOCAB* vocab, const char* out,
                          const int* ref, int n, int generated)
{
    if (generated != n)
        return 0;
    for (int i = 0; i < n; i++) {
        if (ref[i] <= 0 || ref[i] >= vocab->size)
            return 0;
        const char* word = vocab_word(vocab,ref[i]);
        size_t len = strlen(word);
        if (strncmp(out,word,len) != 0)
            return 0;
        out += len;
        if (i + 1 < n) {
            if (*out != ' ')
                return 0;
            out++;
        }
    }
    return *out == '\0';
}

/* Test complete QA records using the same unit boundaries as lmtrain.
 * Never put reference answer tokens in the generation seed.
 */
static int test_generate(LM* m, const VOCAB* vocab, char** files, int nfiles,
                         const char* data_dir, int* fw, int max_file_words,
                         int bos_id, int sep_id, int eos_id, int max_new,
                         float temperature, int top_k, int repeat_window,
                         float repeat_penalty)
{
    long long tested = 0, matches = 0, skipped = 0;
    int steps = max_new < m->T ? max_new : m->T;
    int out_size = output_size(vocab,steps);
    if (out_size <= 0)
        return -1;
    char* out = allocmem(1,out_size,char);
    for (int fi = 0; fi < nfiles; fi++) {
        int n = process_text_file(files[fi],data_dir,vocab->hmap,0,
                                  vocab->size,NULL,fw,max_file_words,255,
                                  vocab->token_flags);
        int pos = 0;
        while (pos < n && fw[pos] != bos_id)
            pos++;
        if (pos >= n) {
            fprintf(stderr,"lmgen: no QA units in %s\n",files[fi]);
            continue;
        }
        while (pos < n) {
            int base = pos, uend, nextpos;
            unit_bounds(fw,n,base,bos_id,eos_id,&uend,&nextpos);
            pos = nextpos;
            int last_sep = -1, prev_sep = -1;
            for (int t = base + 1; t < uend; t++) {
                if (fw[t] == sep_id) {
                    prev_sep = last_sep;
                    last_sep = t;
                }
            }
            int ref_end = uend;
            if (fw[ref_end - 1] == eos_id)
                ref_end--;
            /* Match the training length policy; require a reference answer. */
            if (uend - base > m->T || last_sep < 0 || last_sep + 1 >= ref_end) {
                skipped++;
                continue;
            }
            int seedlen = last_sep - base + 1;
            int limit = max_new < m->T - seedlen ? max_new : m->T - seedlen;
            if (limit <= 0) {
                skipped++;
                continue;
            }
            float reject_prob;
            int generated = lm_generate(m,vocab->hmap,fw + base,seedlen,
                                        limit,out,out_size,temperature,top_k,
                                        repeat_penalty,repeat_window,&reject_prob);
            if (generated < 0) {
                skipped++;
                fprintf(stderr,"lmgen: generation failed in %s\n",files[fi]);
                continue;
            }
            tested++;
            int ref_len = ref_end - last_sep - 1;
            int match = answer_matches(vocab,out,fw + last_sep + 1,
                                       ref_len,generated);
            matches += match;
            int qstart = prev_sep >= 0 ? prev_sep + 1 : base + 1;
            printf("\nExample %lld (%s)\nQuestion: ",tested,files[fi]);
            print_tokens(vocab,fw + qstart,last_sep - qstart);
            printf("\nGenerated: %s\nReference: ",out);
            print_tokens(vocab,fw + last_sep + 1,ref_len);
            printf("\nExact match: %s%s\n",match ? "yes" : "no",
                   generated == limit ? " (generation limit reached)" : "");
            if (reject_prob >= 0.0f)
                printf("Reject probability: %.9g\n",reject_prob);
        }
    }
    printf("\nQA test: %lld example(s), %lld exact match(es), %.2f%%, "
           "%lld skipped\n",tested,matches,
           tested ? 100.0 * matches / tested : 0.0,skipped);
    freemem(out);
    return tested > 0 ? 0 : -1;
}

int main(int argc, char** argv)
{
    char* model_file     = "lmtrain.model";
    int   max_new_tokens = 20;
    float temperature    = 0.8;
    int   top_k          = 40;
    int   repeat_window  = 32;
    float repeat_penalty = 3.7;
    int   seed_val       = 0;     /* RNG seed; 0 -> derive from clock */
    int temperature_set = 0, penalty_set = 0;
    int   seed_set       = 0;
    char* blas_cores     = "0,2,4,6";

    const char* test_list = NULL;
    const char* valid_list = NULL;
    const char* data_dir = ".";
    const char* valid_dir = NULL;
    int answer_only = 0, reset_at_bos = 0;
    int test_only = 0, test_gen = 0;
    enum { OPT_ANSWER = 256, OPT_RESET, OPT_TEST_LIST, OPT_VALID_LIST,
           OPT_DATA_DIR, OPT_VALID_DIR, OPT_TEST_ONLY, OPT_TEST_GENERATE };

    static struct option long_opts[] = {
        {"answer-only",    no_argument,       0, OPT_ANSWER},
        {"reset-at-bos",   no_argument,       0, OPT_RESET},
        {"test-list",      required_argument, 0, OPT_TEST_LIST},
        {"valid-list",     required_argument, 0, OPT_VALID_LIST},
        {"data-dir",       required_argument, 0, OPT_DATA_DIR},
        {"valid-dir",      required_argument, 0, OPT_VALID_DIR},
        {"test-only",      no_argument,       0, OPT_TEST_ONLY},
        {"test-generate",  no_argument,       0, OPT_TEST_GENERATE},
        {"model",          required_argument, 0, 'l'},
        {"max-tokens",     required_argument, 0, 'n'},
        {"temperature",    required_argument, 0, 't'},
        {"top-k",          required_argument, 0, 'k'},
        {"repeat-window",  required_argument, 0, 'w'},
        {"repeat-penalty", required_argument, 0, 'p'},
        {"seed",           required_argument, 0, 's'},
        {"cores",          required_argument, 0, 'c'},
        {"help",           no_argument,       0, 'h'},
        {0,0,0,0}
    };

    /* Leading '+' stops option parsing at the first non-option argument, so
     * every argument after the options is treated as the prompt verbatim
     * (even if a prompt word happens to start with '-').
     */
    int opt;
    while ((opt = getopt_long(argc,argv,"+l:n:t:k:w:p:s:c:h",
                              long_opts,NULL)) != -1) {
        switch (opt) {
            case OPT_ANSWER: answer_only = 1; break;
            case OPT_RESET: reset_at_bos = 1; break;
            case OPT_TEST_LIST: test_list = optarg; break;
            case OPT_VALID_LIST: valid_list = optarg; break;
            case OPT_DATA_DIR: data_dir = optarg; break;
            case OPT_VALID_DIR: valid_dir = optarg; break;
            case OPT_TEST_ONLY: test_only = 1; break;
            case OPT_TEST_GENERATE: test_gen = 1; break;
            case 'l': model_file     = optarg;       break;
            case 'n': max_new_tokens = atoi(optarg); break;
            case 't': temperature    = atof(optarg); temperature_set = 1; break;
            case 'k': top_k          = atoi(optarg); break;
            case 'w': repeat_window  = atoi(optarg); break;
            case 'p': repeat_penalty = atof(optarg); penalty_set = 1; break;
            case 's': seed_val = atoi(optarg); seed_set = 1; break;
            case 'c': blas_cores     = optarg;       break;
            case 'h': printf("%s",usage); return 0;
            default:  fprintf(stderr,"%s",usage);    return -1;
        }
    }

    if (max_new_tokens < 1) {
        fprintf(stderr,"lmgen: invalid max-tokens %d\n",max_new_tokens);
        return -1;
    }

    if (repeat_window < 0 || !isfinite(temperature) || !isfinite(repeat_penalty)) {
        fprintf(stderr,"lmgen: invalid generation parameters\n");
        return -1;
    }

    if (test_list && valid_list) {
        fprintf(stderr,"lmgen: specify only one file list\n");
        return -1;
    }
    const char* list_file = test_list ? test_list : valid_list;
    const char* list_dir = valid_list && valid_dir ? valid_dir : data_dir;
    if (list_file && !test_only && !test_gen) {
        test_only = valid_list != NULL;
        test_gen = test_list != NULL;
    }
    if (((test_only || test_gen) && !list_file) ||
            (list_file && optind < argc)) {
        fprintf(stderr,"lmgen: file testing requires a list and no prompt\n");
        return -1;
    }
    /* File-based QA tests default to greedy decoding without repetition penalty.
     * Explicit sampling options are still honored. */
    if (test_gen) {
        if (!temperature_set) temperature = 0;
        if (!penalty_set) repeat_penalty = 1;
    }

    char* p = blas_cores;
    int cores[256];
    int core_cnt = 0;
    while (*p != '\0' && core_cnt < (int)(sizeof(cores)/sizeof(cores[0]))) {
        cores[core_cnt++] = strtol(p,&p,10);
        if (*p == ',') p++;
    }
    openblas_use_cpus(cores,core_cnt);

    /* Load the trained model and its vocabulary. */
    VOCAB* vocab = NULL;
    LMPARAM st;
    LM* m = load_lm(model_file,&vocab,&st);
    if (m == NULL) {
        fprintf(stderr,"lmgen: failed to load model from '%s'\n",model_file);
        return -1;
    }

    /* Seed the sampler: fixed seed for reproducibility, else from the clock. */
    if (!seed_set)
        seed_val = (int) (current_time() * 1000.0);
    init_lrng(seed_val);

    int bos_id = hashmap_str2inx(vocab->hmap,"<bos>",0);
    int sep_id = hashmap_str2inx(vocab->hmap,"<sep>",0);
    int eos_id = hashmap_str2inx(vocab->hmap,"<eos>",0);
    int status = 0;
    int use_reset = reset_at_bos || st.reset_at_bos || answer_only;
    if ((use_reset || test_gen) && (bos_id <= 0 || eos_id <= 0)) {
        fprintf(stderr,"lmgen: BOS/EOS not present in vocabulary\n");
        status = -1;
        goto done;
    }
    if ((answer_only || test_gen) && sep_id <= 0) {
        fprintf(stderr,"lmgen: SEP not present in vocabulary\n");
        status = -1;
        goto done;
    }
    m->bos_id = use_reset ? bos_id : 0;
    if (m->T <= 1 || m->T == INT_MAX) {
        fprintf(stderr,"lmgen: invalid context length\n");
        status = -1;
        goto done;
    }
    printf("Loaded '%s': vocab %d, model_dim %d, context %d\n",
           model_file,m->V,m->E,m->T);
    fflush(stdout);

    if (list_file) {
        int nfiles = 0;
        char** files = read_text_file_list(list_file,list_dir,&nfiles);
        if (files == NULL || nfiles <= 0) {
            fprintf(stderr,"lmgen: failed to read file list '%s'\n",list_file);
            if (files != NULL) free_text_file_list(files,nfiles);
            status = -1;
            goto done;
        }
        const int max_file_words = 1000000;
        int* file_words = allocmem(1,max_file_words,int);
        if (test_only) {
            int* score_mask = answer_only ? allocmem(1,max_file_words,int) : NULL;
            double top1, ppl;
            if (validate(m,vocab,files,nfiles,list_dir,vocab->size,file_words,
                         max_file_words,answer_only,sep_id,score_mask,&top1,&ppl) == 0)
                printf("%s test: top-1 %.2f%% perplexity %.4f\n",
                       answer_only ? "Answer-only" : "All-token",top1,ppl);
            else
                status = -1;
            if (score_mask != NULL) freemem(score_mask);
        }
        if (test_gen && test_generate(m,vocab,files,nfiles,list_dir,file_words,
                                     max_file_words,bos_id,sep_id,eos_id,
                                     max_new_tokens,temperature,top_k,
                                     repeat_window,repeat_penalty) != 0)
            status = -1;
        freemem(file_words);
        free_text_file_list(files,nfiles);
    } else {
        int* seed_tokens = allocmem(1,m->T + 1,int);
        if (optind < argc) {
            size_t size = 1;
            for (int i = optind; i < argc; i++) {
                size_t len = strlen(argv[i]);
                if (len >= INT_MAX || size > (size_t) INT_MAX - len - 1) {
                    status = -1;
                    break;
                }
                size += len + 1;
            }
            if (status == 0) {
                char* prompt = allocmem(1,(int) size,char);
                char* dst = prompt;
                for (int i = optind; i < argc; i++) {
                    if (i > optind) *dst++ = ' ';
                    size_t len = strlen(argv[i]);
                    memcpy(dst,argv[i],len);
                    dst += len;
                }
                *dst = '\0';
                int n = prompt_tokens(vocab,prompt,seed_tokens,m->T,
                                      answer_only,bos_id,sep_id,eos_id);
                status = generate_and_print(m,vocab,seed_tokens,n,max_new_tokens,
                                            temperature,top_k,repeat_window,
                                            repeat_penalty);
                freemem(prompt);
            }
        } else {
            char* line = NULL;
            size_t capacity = 0;
            for (;;) {
                printf("> ");
                fflush(stdout);
                if (getline(&line,&capacity,stdin) < 0) {
                    printf("\nBye\n");
                    break;
                }
                int n = prompt_tokens(vocab,line,seed_tokens,m->T,
                                      answer_only,bos_id,sep_id,eos_id);
                if (n <= 0) continue;
                generate_and_print(m,vocab,seed_tokens,n,max_new_tokens,
                                   temperature,top_k,repeat_window,repeat_penalty);
            }
            free(line);
        }
        freemem(seed_tokens);
    }

done:
    lm_free(m);
    vocab_free(vocab);
    return status;
}
