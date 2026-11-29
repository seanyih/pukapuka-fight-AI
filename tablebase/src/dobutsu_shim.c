/* Glue between pukapuka-fight-AI and the vendored clausecker/dobutsu code.
 * See third_party/dobutsu/COPYING for the license of that code. */
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../third_party/dobutsu/dobutsutable.h"
#include "pukapuka/dobutsu_shim.h"

static void to_pos(struct position* q, const cs_pos* p) {
  memcpy(q->pieces, p->pieces, 8);
  q->status = p->status;
  populate_map(q);
}
static void from_pos(cs_pos* p, const struct position* q) {
  memcpy(p->pieces, q->pieces, 8);
  p->status = q->status;
}

int cs_valid(const cs_pos* p) {
  struct position q;
  to_pos(&q, p);
  return position_valid(&q);
}

int cs_generate(const cs_pos* p, int piece[CS_MAX_MOVES], int to[CS_MAX_MOVES]) {
  struct position q;
  struct move moves[MAX_MOVES];
  size_t i, n;
  to_pos(&q, p);
  n = generate_moves(moves, &q);
  for (i = 0; i < n; i++) {
    piece[i] = (int)moves[i].piece;
    to[i] = (int)moves[i].to;
  }
  return (int)n;
}

int cs_play(cs_pos* p, int piece, int to) {
  struct position q;
  struct move m;
  int r;
  to_pos(&q, p);
  m.piece = (unsigned)piece;
  m.to = (unsigned)to;
  r = play_move(&q, &m);
  from_pos(p, &q);
  return r;
}

int cs_stm_can_win_now(const cs_pos* p) {
  struct position q;
  to_pos(&q, p);
  return gote_moves(&q) ? sente_in_check(&q) : gote_in_check(&q);
}

struct cs_tb {
  struct tablebase* tb;
};

long long cs_tb_expected_size(void) { return (long long)sizeof(((struct tablebase*)0)->positions); }

cs_tb* cs_tb_load(const char* path, char* err, int errlen) {
  FILE* f = fopen(path, "rb");
  struct tablebase* tb = NULL;
  cs_tb* h;
  size_t len = strlen(path);
  if (f == NULL) {
    if (err) snprintf(err, (size_t)errlen, "cannot open %s: %s", path, strerror(errno));
    return NULL;
  }
  if (len > 3 && strcmp(path + len - 3, ".xz") == 0) {
#ifdef DOBUTSU_HAVE_LZMA
    tb = read_tablebase(f);
    if (tb == NULL && err) snprintf(err, (size_t)errlen, "failed to decode %s", path);
#else
    if (err) snprintf(err, (size_t)errlen, "built without liblzma: decompress %s with xz -d first", path);
#endif
  } else {
    tb = (struct tablebase*)malloc(sizeof *tb);
    if (tb == NULL) {
      if (err) snprintf(err, (size_t)errlen, "out of memory");
    } else if (fread((void*)tb->positions, sizeof tb->positions, 1, f) != 1) {
      if (err) snprintf(err, (size_t)errlen, "%s is not a complete dobutsu.tb (expected %lld bytes)", path,
                        (long long)sizeof tb->positions);
      free(tb);
      tb = NULL;
    }
  }
  fclose(f);
  if (tb == NULL) return NULL;
  h = (cs_tb*)malloc(sizeof *h);
  if (h == NULL) {
    free(tb);
    return NULL;
  }
  h->tb = tb;
  return h;
}

void cs_tb_free(cs_tb* h) {
  if (h) {
    free_tablebase(h->tb);
    free(h);
  }
}

int cs_tb_lookup(const cs_tb* h, const cs_pos* p) {
  struct position q;
  to_pos(&q, p);
  return lookup_position(h->tb, &q);
}

#ifndef _MSC_VER
int cs_tb_generate(const char* path, int threads) {
  FILE* f;
  struct tablebase* tb;
  int r;
  f = fopen(path, "wb");
  if (f == NULL) return -1;
  tb = generate_tablebase(threads);
  if (tb == NULL) {
    fclose(f);
    return -1;
  }
  r = write_tablebase(f, tb);
  fclose(f);
  free_tablebase(tb);
  return r;
}
#else
int cs_tb_generate(const char* path, int threads) {
  (void)path;
  (void)threads;
  return -1;
}
#endif
