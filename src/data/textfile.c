/* Copyright (c) 2023-2026 Gilad Odinak */
/* Reads and tokenizes text files       */
#include <stdio.h>
#include <string.h>
#include <ctype.h>
#include "mem.h"
#include "hash.h"
#include "tokenizer.h"
#include "textfile.h"

/* Processes an ASCII text file to create a word vocabulary, a word frequency
 * table, and/or an array of word tokens.
 *
 * Parameters:
 *   file_name    - Name of file to be processed.
 *   file_dir     - Directory prefix where the file is located (optional).
 *   hmap         - Hashmap that stores the word vocabulary (optional).
 *   add_new      - If non-zero, new words are added to the hashmap.
 *   max_vocab    - Maximum number of words to include in the vocabulary.
 *   word_cnt     - An output array of size max_vocab, where each entry is 
 *                  incremented by the number of times the corresponding word
 *                  appears in the text file (optional, requires hmap).
 *   file_words   - An output array of size max_words, which stores the hashmap
 *                  index for each word encountered in the file. If add_new is
 *                  zero, words not in the vocabulary are ignored (skipped).
 *   max_words    - Size of file_words array
 *   max_word_len - Words longer than this are skipped, ignored.
 *   flags        - Bitwise OR of optional token types (0 = words only):
 *                  TOK_SPECIAL - "<name>" tokens, e.g. <bos>, <eos>, <sep>
 *                  TOK_NUMBER  - numbers, e.g. 42, 3.14, 1,000
 *
 * Returns:
 *  - If hmap is not NULL: Returns the number of words that were not skipped.
 *  - If hmap is NULL: Returns the total number of words.
 *  - Returns -1 on error.
 *
 * Notes:
 *  - Tokens are formed by the rules in tokenizer.h.
 *  - Metadata (<: ... >) is skipped regardless of flags and length,
 *    before vocabulary lookup, counting, or token insertion. An unclosed
 *    annotation is skipped through the end of its line or file.
 *  - When OOV word is encountered, if <unk> exists in the vocabulary, then
 *    the unknown word is replaced with <unk>.
 */
int process_text_file(const char* file_name,
                      const char* file_dir,
                      HASHMAP* hmap, int add_new,
                      int max_vocab, WRDCNT* word_cnt,
                      int *file_words, int max_words, 
                      int max_word_len, int flags)
{
    int maxpath = 512;
    char filepath[2 * maxpath];

    if (file_dir == NULL)
        file_dir = ".";
    int dir_len = strlen(file_dir);
    if (dir_len > 0 && file_dir[dir_len - 1] == '/')
        dir_len--;
    if (dir_len > maxpath) {
        fprintf(stderr,"In process_text_file: "
                "file_dir too long: %d\n",dir_len);
        return -1;
    }
    int name_len = strlen(file_name);
    if (name_len > maxpath) {
        fprintf(stderr,"In process_text_file: "
                "file_name too long: %d\n",name_len);
        return -1;
    }
    snprintf(filepath,sizeof(filepath),
             "%.*s/%.*s",dir_len,file_dir,name_len,file_name);

    FILE* fp = fopen(filepath,"rb");
    if (fp == NULL) {
        fprintf(stderr,"In process_text_file: "
                "failed to open data file '%s' for read\n",file_name);
        return -1;
    }

    char buffer[20000];
    int file_word_cnt = 0; /* Number of words in the file */
    char token[max_word_len + 1]; /* Lowercased copy of current token      */
    int skip = 0; /* Set when an over-long token continues past the buffer */
    int skip_meta = 0; /* Metadata continues past the read buffer */
    int unk_inx = -2; /* Set to <unk> id if one exists, otherwise to -1    */
    for (int cnt, off = 0;;) {
        cnt = fread(buffer + off,1,sizeof(buffer) - off - 1,fp) + off;
        buffer[cnt] = '\0';
        off = 0;
        char* start = buffer;
        if (skip_meta) { /* Skip continuation of metadata */
            start += strcspn(start,">\r\n");
            if (*start == '\0') {
                if (feof(fp))
                    break;
                continue;
            }
            if (*start == '>')
                start++;
            skip_meta = 0;
        }
        char* w = token_start(start,flags);
        if (skip && w == buffer && *w != '<') { /* Skip rest of the token */
            char* e = token_end(w,flags);
            skip = (e == buffer + cnt); /* Still continues past buffer */
            w = skip ? NULL : token_start(e,flags);
        }
        else
            skip = 0;
        while (w != NULL) {
            char* e = token_end(w,flags);
            if (*w == '<' && w[1] == ':') {
                if (*e == '\0' && !feof(fp) && e[-1] != '>') {
                    skip_meta = 1;
                    break;
                }
                w = token_start(e,flags);
                continue;
            }
            if (e == w) { /* '<' not starting a special token: skip it  */
                w = token_start(w + 1,flags);
                continue;
            }
            int len = e - w;
            if (e == buffer + cnt) { /* Last char part of a word         */
                if (!feof(fp)) { /* Word may continue past end of buffer */
                    if (len <= max_word_len) {
                        memmove(buffer,w,len); /* Discard processed data */
                        off = len; /* Will read more data starting here  */
                    }
                    else
                        skip = 1; /* Too long: skip its continuation     */
                    break;
                }
            }
            if (*w == '<' && *(e - 1) != '>') { /* Unclosed at file end  */
                w = token_start(w + 1,flags);
                continue;
            }
            /* Exclude trailing apostrophe (word) or separator (number)  */
            if (*(e - 1) == '\'' || *(e - 1) == '.' || *(e - 1) == ',')
                e--;
            len = e - w;
            if (len <= max_word_len) {
                /* Copy, as the char at e may begin the next token       */
                for (int i = 0; i < len; i++)
                    token[i] = TOK_TOLOWER(w[i]);
                token[len] = '\0';
                if (hmap != NULL) {
                    int inx = hashmap_str2inx(hmap,token,add_new);
                    if (inx < 0) { /* Not found - OOV */
                        if (unk_inx == -2) /* Not yet fetched */
                            unk_inx = hashmap_str2inx(hmap,"<unk>",0);
                        if (unk_inx >= 0) /* <unk> exists in vocab */
                            inx = unk_inx;
                    }
                    if (inx >= 0 && inx < max_vocab) { /* word in vocab */
                        if (word_cnt != NULL) {
                            word_cnt[inx].inx = inx;
                            word_cnt[inx].cnt++;
                        }
                        if (file_words != NULL) {
                            if (file_word_cnt < max_words)
                                file_words[file_word_cnt] = inx;
                            else {
                                fprintf(stderr,
                                    "\nFile contains more than %d words\n",
                                    max_words);
                                return file_word_cnt;
                            }
                        }
                        /* Count only words that are not skipped */
                        file_word_cnt++;
                    }
                }
                else
                    file_word_cnt++; /* Count all words */
            }
            w = token_start(e,flags); /* Continue at end of prev token   */
        }
        if (feof(fp))
            break;
    }
    fclose(fp);
    return file_word_cnt;
}

/* Reads a list file containing file names (one per line), filters to include
 * only those files that end with the ".txt" extension (case-insensitive),
 * verifies that these files exist under the given data directory, and returns
 * an array of the valid file names (without paths).
 *
 * Parameters:
 *   list_file  - Path to a text file containing file names, one per line.
 *   data_dir   - Directory prefix where the data files are located.
 *   num_files  - Pointer to an integer where the function stores the count of
 *                valid files found.
 *
 * Returns an array of pointers to file names, or NULL on failure.
 * The returned array should be freed by calling free_text_file_list().
 */
char** read_text_file_list(const char* list_file,
                           const char* data_dir,
                           int* num_files)
{
    char** file_list = NULL;
    FILE* lfp;
    int maxpath = 512;
    char filepath[maxpath * 3];
    strncpy(filepath,data_dir,maxpath);
    filepath[maxpath - 1] = '\0';
    int pfxlen = strlen(filepath);
    if (filepath[pfxlen - 1] != '/') {
        strcat(filepath,"/");
        pfxlen = strlen(filepath);
    }

    lfp = fopen(list_file,"rb");
    if (lfp == NULL) {
        fprintf(stderr,"In read_file_list: "
                "failed to open list file '%s' for read\n",list_file);
        return NULL;
    }

    int max_files = 0;
    for (;;) {
        char* filename = filepath + pfxlen;
        filename = fgets(filename,maxpath - pfxlen,lfp);
        if (filename == NULL || strlen(filename) == 0)
            break; /* End of file list */
        max_files++;
    }
    fclose(lfp);

    lfp = fopen(list_file,"rb");
    if (lfp == NULL) {
        fprintf(stderr,"In read_file_list: "
                "failed to open list file '%s' for read\n",list_file);
        return NULL;
    }

    file_list = allocmem(max_files + 1,1,char*);

    int file_cnt = 0;
    for (;;) {
        char* filename = filepath + pfxlen;
        filename = fgets(filename,maxpath - pfxlen,lfp);
        if (filename == NULL || strlen(filename) == 0)
            break; /* End of file list */

        filename[strcspn(filename, "\r\n")] = '\0';
        const int fnlen = strlen(filename);

        const char* ext = ".txt";
        int off = fnlen - strlen(ext);
        if (off <= 0 || strcasecmp(filename + off, ext) != 0)
            continue; /* Skip files whose name does not end with ext */

        FILE* fp = fopen(filepath, "rb");
        if (fp == NULL) {
            fprintf(stderr,"In read_file_list: "
                    "failed to open data file '%s' for read\n",filename);
            continue;
        }
        fclose(fp);
        file_list[file_cnt] = allocmem(fnlen + 1,1,char);
        strcpy(file_list[file_cnt],filename);
        file_cnt++;
    }
    *num_files = file_cnt;
    return file_list;
}

/* Frees the memory allocated and returned by read_text_file_list()
 *
 * file_list - An array of pointers to file names
 * num_files - The number of entries in file_list array
 */
void free_text_file_list(char** file_list, int num_files)
{
    for (int i = 0; i < num_files; i++)
        freemem(file_list[i]);
    freemem(file_list);
}
