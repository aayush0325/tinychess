// Batched preparation only. Python inference and game play use python-chess.
#include "chess.hpp"
#include <cstdint>
#include <cstring>

using namespace chess;

// Chessnet records are little-endian, unaligned, and already oriented as White.
static bool pack_one(const uint8_t *record, uint16_t *out, int max_moves, Board &board) {
    uint64_t pieces[12], occupied = 0;
    std::memcpy(pieces, record, sizeof(pieces));
    for (auto mask : pieces) occupied |= mask;
    const int castle = record[96], ep = static_cast<int8_t>(record[97]);
    for (int p = 0; p < 12; ++p) {
        Bitboard mask(pieces[p]);
        while (mask) {
            int s = mask.pop();
            out[s] |= p + 1;
            Bitboard attacks;
            switch (p % 6) {
                case 0: attacks = attacks::pawn(p < 6 ? Color::WHITE : Color::BLACK, s); break;
                case 1: attacks = attacks::knight(s); break;
                case 2: attacks = attacks::bishop(s, Bitboard(occupied)); break;
                case 3: attacks = attacks::rook(s, Bitboard(occupied)); break;
                case 4: attacks = attacks::queen(s, Bitboard(occupied)); break;
                case 5: attacks = attacks::king(s); break;
            }
            while (attacks) out[attacks.pop()] |= 1u << (4 + p);
        }
    }

    // Use the library's public FEN loader rather than relying on its internal layout.
    std::string fen;
    fen.reserve(96);
    for (int r = 7; r >= 0; --r) {
        int spaces = 0;
        for (int f = 0; f < 8; ++f) {
            int p = out[r * 8 + f] & 15;
            if (!p) { ++spaces; continue; }
            if (spaces) fen += char('0' + spaces);
            spaces = 0;
            fen += " PNBRQKpnbrqk"[p];
        }
        if (spaces) fen += char('0' + spaces);
        if (r) fen += '/';
    }
    fen += " w ";
    if (!castle) fen += '-';
    const int rooks[] = {7, 0, 63, 56};
    for (int i = 0; i < 4; ++i) {
        if (castle & (1 << i)) {
            fen += "KQkq"[i];
            auto &rook = out[rooks[i]];
            rook = (rook & ~15) | (i < 2 ? 13 : 14);
        }
    }
    if (ep < 0) {
        fen += " -";
    } else {
        if (ep < 40 || ep >= 48) return false;
        fen += ' ';
        fen += char('a' + ep % 8);
        fen += '6';
        out[ep] |= 15;
    }
    fen += " 0 1";
    if (!board.setFen(fen)) return false;
    Movelist moves;
    movegen::legalmoves(moves, board);
    if (moves.empty() || moves.size() > max_moves) return false;
    int n = 64;
    for (auto move : moves) {
        int src = move.from().index(), dst = move.to().index();
        // This library encodes a castle as king-to-rook.
        if (move.typeOf() == Move::CASTLING) dst = dst == 7 ? 6 : 2;
        if (move.typeOf() == Move::PROMOTION && move.promotionType() != PieceType::QUEEN)
            dst = 64 + (int(move.promotionType()) - 1) * 8 + dst % 8;
        out[n++] = src * 88 + dst;
    }
    return true;
}

extern "C" int pack(const uint8_t *records, uint16_t *rows, int count, int max_moves, int threads) {
    int failed = 0;
    #pragma omp parallel num_threads(threads) reduction(+:failed)
    {
        Board board;
        #pragma omp for
        for (int i = 0; i < count; ++i) {
            auto out = rows + i * (64 + max_moves + 3);
            std::fill_n(out, 64, 0);
            std::fill_n(out + 64, max_moves, 0xffff);
            if (!pack_one(records + i * 106, out, max_moves, board)) ++failed;
        }
    }
    return failed;
}
