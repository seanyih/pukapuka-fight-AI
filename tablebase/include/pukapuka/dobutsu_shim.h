/* Flat C interface to the vendored clausecker/dobutsu code (third_party/dobutsu).
 * Square numbering is clausecker's: 0..11, square = rank*3 + file where rank 0 is
 * Sente's home rank; +16 (CS_GOTE) = owned by Gote; 12 (CS_HAND) = in hand.
 * Piece slots: 0,1 chick; 2,3 giraffe; 4,5 elephant; 6 Sente lion; 7 Gote lion.
 * status: bit k = slot k is promoted (only slots 0,1); bit 8 = Gote to move. */
#ifndef PK_DOBUTSU_SHIM_H
#define PK_DOBUTSU_SHIM_H
#ifdef __cplusplus
extern "C" {
#endif

enum { CS_GOTE = 16, CS_HAND = 12, CS_GOTE_MOVES = 256, CS_MAX_MOVES = 40 };

typedef struct cs_pos {
  unsigned char pieces[8];
  unsigned status;
} cs_pos;

/* rules */
int cs_valid(const cs_pos* p);
int cs_generate(const cs_pos* p, int piece[CS_MAX_MOVES], int to[CS_MAX_MOVES]);
int cs_play(cs_pos* p, int piece, int to); /* returns 1 if the game ends (lion captured / ascension) */
int cs_stm_can_win_now(const cs_pos* p);   /* side to move can capture the lion or ascend */

/* tablebase */
typedef struct cs_tb cs_tb;
long long cs_tb_expected_size(void);      /* bytes of an uncompressed dobutsu.tb */
cs_tb* cs_tb_load(const char* path, char* err, int errlen); /* raw .tb (or .xz if built with liblzma) */
void cs_tb_free(cs_tb* tb);
int cs_tb_lookup(const cs_tb* tb, const cs_pos* p); /* tb_entry: >0 win in N, 0 draw, <0 loss in N (double moves) */
int cs_tb_generate(const char* path, int threads); /* builds dobutsu.tb (0 on success); not on MSVC */

#ifdef __cplusplus
}
#endif
#endif
