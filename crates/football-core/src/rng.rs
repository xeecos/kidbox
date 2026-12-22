//! 确定性随机数发生器：保留旧版 `xorshift32` 兼容既有金样测试，同时提供无外部依赖的 `ChaCha8Rng`
//! 供多环境并行强化学习训练使用（支持 `(seed, stream)` 独立随机流）。

#[inline]
fn splitmix64(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn quarter_round(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    state[a] = state[a].wrapping_add(state[b]);
    state[d] ^= state[a];
    state[d] = state[d].rotate_left(16);

    state[c] = state[c].wrapping_add(state[d]);
    state[b] ^= state[c];
    state[b] = state[b].rotate_left(12);

    state[a] = state[a].wrapping_add(state[b]);
    state[d] ^= state[a];
    state[d] = state[d].rotate_left(8);

    state[c] = state[c].wrapping_add(state[d]);
    state[b] ^= state[c];
    state[b] = state[b].rotate_left(7);
}

/// 纯 Rust 零依赖 RFC 8439 ChaCha8（4 双轮 = 8 轮），64-bit block counter + 64-bit stream。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChaCha8Rng {
    key: [u32; 8],
    nonce: [u32; 2],
    counter: u64,
    buffer: [u32; 16],
    index: usize,
}

impl ChaCha8Rng {
    pub fn from_seed_stream(seed: u64, stream: u64) -> Self {
        let mut sm = seed ^ stream.rotate_left(32).wrapping_mul(0xD1B5_4A32_D192_ED03);
        let mut key = [0u32; 8];
        for i in 0..4 {
            let v = splitmix64(&mut sm);
            key[i * 2] = v as u32;
            key[i * 2 + 1] = (v >> 32) as u32;
        }
        let nonce = [stream as u32, (stream >> 32) as u32];
        Self {
            key,
            nonce,
            counter: 0,
            buffer: [0u32; 16],
            index: 16,
        }
    }

    #[inline]
    pub fn from_seed(seed: u64) -> Self {
        Self::from_seed_stream(seed, 0)
    }

    fn refill(&mut self) {
        let initial: [u32; 16] = [
            0x6170_7865,
            0x3320_646e,
            0x7962_2d32,
            0x6b20_6574,
            self.key[0],
            self.key[1],
            self.key[2],
            self.key[3],
            self.key[4],
            self.key[5],
            self.key[6],
            self.key[7],
            self.counter as u32,
            (self.counter >> 32) as u32,
            self.nonce[0],
            self.nonce[1],
        ];
        let mut working = initial;
        for _ in 0..4 {
            // column rounds
            quarter_round(&mut working, 0, 4, 8, 12);
            quarter_round(&mut working, 1, 5, 9, 13);
            quarter_round(&mut working, 2, 6, 10, 14);
            quarter_round(&mut working, 3, 7, 11, 15);
            // diagonal rounds
            quarter_round(&mut working, 0, 5, 10, 15);
            quarter_round(&mut working, 1, 6, 11, 12);
            quarter_round(&mut working, 2, 7, 8, 13);
            quarter_round(&mut working, 3, 4, 9, 14);
        }
        for i in 0..16 {
            self.buffer[i] = working[i].wrapping_add(initial[i]);
        }
        self.counter = self.counter.wrapping_add(1);
        self.index = 0;
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        if self.index >= 16 {
            self.refill();
        }
        let v = self.buffer[self.index];
        self.index += 1;
        v
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let lo = self.next_u32() as u64;
        let hi = self.next_u32() as u64;
        lo | (hi << 32)
    }

    /// `[0.0, 1.0]` 均匀分布。
    #[inline]
    pub fn f32(&mut self) -> f32 {
        (self.next_u32() & 0x00ff_ffff) as f32 / 16_777_215.0
    }

    /// `[min, max]` 均匀分布。
    #[inline]
    pub fn range(&mut self, min: f32, max: f32) -> f32 {
        min + (max - min) * self.f32()
    }

    /// `[0, upper)` 整数。
    #[inline]
    pub fn usize(&mut self, upper: usize) -> usize {
        if upper == 0 {
            0
        } else {
            (self.next_u32() as usize) % upper
        }
    }
}

/// 双后端确定性随机源：
/// - `XorShift32`：与原 `math::Rng` 逐位一致，保证旧种子/金样测试零变化。
/// - `ChaCha8`：用于并行无头仿真与强化学习训练环境，避免多流相关性。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Rng {
    XorShift32(u32),
    ChaCha8(ChaCha8Rng),
}

impl Rng {
    #[inline]
    pub fn new(seed: u32) -> Self {
        Self::XorShift32(seed.max(1))
    }

    #[inline]
    pub fn chacha8(seed: u64, stream: u64) -> Self {
        Self::ChaCha8(ChaCha8Rng::from_seed_stream(seed, stream))
    }

    #[inline]
    pub fn is_chacha8(&self) -> bool {
        matches!(self, Self::ChaCha8(_))
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        match self {
            Self::XorShift32(state) => {
                let mut x = *state;
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                *state = x;
                x
            }
            Self::ChaCha8(rng) => rng.next_u32(),
        }
    }

    /// `[0.0, 1.0]` 均匀分布。
    #[inline]
    pub fn f32(&mut self) -> f32 {
        (self.next_u32() & 0x00ff_ffff) as f32 / 16_777_215.0
    }

    /// `[min, max]` 均匀分布。
    #[inline]
    pub fn range(&mut self, min: f32, max: f32) -> f32 {
        min + (max - min) * self.f32()
    }

    /// `[0, upper)` 整数。
    #[inline]
    pub fn usize(&mut self, upper: usize) -> usize {
        if upper == 0 {
            0
        } else {
            (self.next_u32() as usize) % upper
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn legacy_xorshift32_matches_original_bit_for_bit() {
        let mut r = Rng::new(42);
        let mut state: u32 = 42;
        for _ in 0..64 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            assert_eq!(r.next_u32(), state);
        }
        assert!(!r.is_chacha8());
        let mut r0 = Rng::new(0);
        let mut s0: u32 = 1;
        s0 ^= s0 << 13;
        s0 ^= s0 >> 17;
        s0 ^= s0 << 5;
        assert_eq!(r0.next_u32(), s0);
    }

    #[test]
    fn chacha8_is_deterministic_across_refills() {
        let mut a = ChaCha8Rng::from_seed_stream(0x2002_1122_3344_5566, 7);
        let mut b = ChaCha8Rng::from_seed_stream(0x2002_1122_3344_5566, 7);
        for _ in 0..100 {
            assert_eq!(a.next_u32(), b.next_u32());
        }
        let mut c = Rng::chacha8(1234, 9);
        assert!(c.is_chacha8());
        let mut d = ChaCha8Rng::from_seed_stream(1234, 9);
        assert_eq!(c.next_u32(), d.next_u32());
    }

    #[test]
    fn chacha8_distinct_streams_have_no_first_word_collisions() {
        let mut seen = HashSet::new();
        for stream in 0u64..256 {
            let mut r = ChaCha8Rng::from_seed_stream(0xDEAD_BEEF_CAFE_BABE, stream);
            assert!(seen.insert(r.next_u32()), "stream {stream} collided");
        }
    }

    #[test]
    fn chacha8_ranges_are_bounded() {
        let mut r = ChaCha8Rng::from_seed(999);
        assert_eq!(r.usize(0), 0);
        for _ in 0..512 {
            let f = r.f32();
            assert!((0.0..=1.0).contains(&f));
            let x = r.range(-3.5, 7.25);
            assert!((-3.5..=7.25).contains(&x));
            assert!(r.usize(11) < 11);
        }
        let _ = r.next_u64();
    }
}
