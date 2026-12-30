//! The places where the vector kernels turn an index into a reference. A kernel walks several rows of one slice at
//! once, group by group and block by block; a slice index per load costs a comparison per row in its inner loop. A
//! `Table` checks the whole walk once, when it is made; the rows, groups and blocks taken from it are then compared
//! with its counts only, and in a loop over these counts the compiler drops the comparisons.
#![allow(unsafe_code)]
#![cfg_attr(not(any(target_arch = "aarch64", target_arch = "x86_64")), allow(dead_code))] // each target has its own kernels

use core::marker::PhantomData;

/// Do `rows` rows of `groups` x `len` blocks of `N` values, `stride` values apart, end inside `have` values?
#[inline(always)]
fn fits<const N: usize>(have: usize, rows: usize, stride: usize, groups: usize, len: usize) -> bool {
    const { assert!(N <= 128) };
    if rows == 0 {
        return true;
    }
    // counts under 2^28: the end is under 2^56 + 2^63, so one comparison stands for a checked operation each
    let [rows, stride, groups, len] = [rows as u64, stride as u64, groups as u64, len as u64];
    (rows | stride | groups | len) >> 28 == 0 && (rows - 1) * stride + groups * len * N as u64 <= have as u64
}

/// `rows` rows, their starts `stride` values apart, of `groups` groups of `len` blocks of `N` values, in one slice.
pub struct Table<'a, T, const N: usize> {
    first: *const T,
    stride: usize,
    rows: usize,
    groups: usize,
    len: usize,
    of: PhantomData<&'a [T]>,
}

impl<'a, T, const N: usize> Table<'a, T, N> {
    /// Panics when the rows do not end inside `v`.
    #[inline(always)]
    pub fn new(v: &'a [T], rows: usize, stride: usize, groups: usize, len: usize) -> Self {
        assert!(fits::<N>(v.len(), rows, stride, groups, len), "a kernel's rows end past their slice");
        Table { first: v.as_ptr(), stride, rows, groups, len, of: PhantomData }
    }

    /// Rows `from .. from + R`; `groups` and `len` are the table's: with the caller's own numbers in the view, the
    /// comparisons in a loop over them fall away for every table that the loop walks.
    #[inline(always)]
    pub fn rows<const R: usize>(&self, from: usize, groups: usize, len: usize) -> Rows<'a, T, R, N> {
        assert!(R > 0 && from < self.rows && R <= self.rows - from, "a kernel's rows past the last");
        assert!(groups == self.groups && len == self.len, "a kernel's groups are not the table's");
        // SAFETY: `new` found the start of every row inside the slice (or at its end, when a row is empty).
        let first = unsafe { self.first.add(from * self.stride) };
        Rows { first, stride: self.stride, groups, len, of: PhantomData }
    }
}

/// `R` rows of a `Table`.
pub struct Rows<'a, T, const R: usize, const N: usize> {
    first: *const T,
    stride: usize,
    groups: usize,
    len: usize,
    of: PhantomData<&'a [T]>,
}

impl<'a, T, const R: usize, const N: usize> Rows<'a, T, R, N> {
    /// Group `c` of every row.
    #[inline(always)]
    pub fn group(&self, c: usize) -> Group<'a, T, R, N> {
        assert!(c < self.groups);
        // SAFETY: `Table::new` found every group of the first row inside the slice.
        let first = unsafe { self.first.add(c * self.len * N) };
        Group { first, stride: self.stride, len: self.len, of: PhantomData }
    }
}

/// One group of `len` blocks in each of `R` rows.
pub struct Group<'a, T, const R: usize, const N: usize> {
    first: *const T,
    stride: usize,
    len: usize,
    of: PhantomData<&'a [T]>,
}

impl<'a, T, const R: usize, const N: usize> Group<'a, T, R, N> {
    /// Block `i` of row `r`.
    #[inline(always)]
    pub fn at(&self, r: usize, i: usize) -> &'a [T; N] {
        assert!(r < R && i < self.len);
        // SAFETY: `Table::new` found every block of every group of every row inside the slice.
        let p = unsafe { self.first.add(r * self.stride + i * N) };
        // SAFETY: as above, all N values; the slice is borrowed for 'a and an array has its element's alignment.
        unsafe { &*p.cast() }
    }
}

/// `rows` rows of `len` blocks of `N` values to write into, one block at a time.
pub struct TableMut<'a, T, const N: usize> {
    first: *mut T,
    stride: usize,
    rows: usize,
    len: usize,
    of: PhantomData<&'a mut [T]>,
}

impl<'a, T, const N: usize> TableMut<'a, T, N> {
    /// Panics when the rows do not end inside `v`.
    #[inline(always)]
    pub fn new(v: &'a mut [T], rows: usize, stride: usize, len: usize) -> Self {
        assert!(fits::<N>(v.len(), rows, stride, 1, len), "a kernel's rows end past their slice");
        TableMut { first: v.as_mut_ptr(), stride, rows, len, of: PhantomData }
    }

    /// Rows `from .. from + R`.
    #[inline(always)]
    pub fn rows<const R: usize>(&mut self, from: usize) -> RowsMut<'_, T, R, N> {
        assert!(R > 0 && from < self.rows && R <= self.rows - from, "a kernel's rows past the last");
        // SAFETY: `new` found the start of every row inside the slice (or at its end, when a row is empty).
        let first = unsafe { self.first.add(from * self.stride) };
        RowsMut { first, stride: self.stride, len: self.len, of: PhantomData }
    }
}

/// `R` rows of a `TableMut`.
pub struct RowsMut<'a, T, const R: usize, const N: usize> {
    first: *mut T,
    stride: usize,
    len: usize,
    of: PhantomData<&'a mut [T]>,
}

impl<T, const R: usize, const N: usize> RowsMut<'_, T, R, N> {
    /// Block `i` of row `r`.
    #[inline(always)]
    pub fn at(&mut self, r: usize, i: usize) -> &mut [T; N] {
        assert!(r < R && i < self.len);
        // SAFETY: `TableMut::new` found every block of every row inside the slice.
        let p = unsafe { self.first.add(r * self.stride + i * N) };
        // SAFETY: as above, all N values; the slice is borrowed mutably as long as this view lives, and `&mut self`
        // lets out one block at a time.
        unsafe { &mut *p.cast() }
    }
}

/// The first `N` values of `v`; panics when there are fewer.
#[inline(always)]
pub fn array<T, const N: usize>(v: &[T]) -> &[T; N] {
    match v.first_chunk() {
        Some(a) => a,
        None => panic!("a kernel's slice is too short"),
    }
}

/// `array` to write into.
#[inline(always)]
pub fn array_mut<T, const N: usize>(v: &mut [T]) -> &mut [T; N] {
    match v.first_chunk_mut() {
        Some(a) => a,
        None => panic!("a kernel's slice is too short"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_are_the_slices_blocks() {
        let v: [i32; 35] = core::array::from_fn(|i| i as i32);
        // 3 rows, 13 apart, of 2 groups of 2 blocks of 2: the last one ends at 26 + 8 = 34
        let t = Table::<i32, 2>::new(&v, 3, 13, 2, 2);
        let g = t.rows::<2>(1, 2, 2).group(1);
        assert_eq!((g.at(0, 0), g.at(1, 1)), (&[17, 18], &[32, 33]));
        assert_eq!(t.rows::<3>(0, 2, 2).group(0).at(2, 1), &[28, 29]);
        assert_eq!(array::<_, 2>(&v), &[0, 1]);
    }

    #[test]
    fn mutable_tables_write_the_slices_blocks() {
        let mut v = [0u8; 12];
        let mut t = TableMut::<u8, 2>::new(&mut v, 3, 5, 1);
        let mut r = t.rows::<2>(1);
        *r.at(1, 0) = [1, 2];
        *r.at(0, 0) = [3, 4];
        *t.rows::<1>(0).at(0, 0) = [5, 6];
        *array_mut(&mut v[8..]) = [7];
        assert_eq!(v, [5, 6, 0, 0, 0, 3, 4, 0, 7, 0, 1, 2]);
    }

    #[test]
    fn past_the_slice_is_refused() {
        fn refused(f: impl FnOnce() + std::panic::UnwindSafe) {
            assert!(std::panic::catch_unwind(f).is_err());
        }
        type T<'a> = Table<'a, u8, 2>;
        const BIG: usize = usize::MAX;
        let v = [0u8; 23];
        // the table itself: one value too many, sizes that overflow
        refused(move || _ = T::new(&v, 3, 8, 2, 2));
        refused(move || _ = T::new(&v, 3, BIG / 2 + 1, 1, 1));
        refused(move || _ = T::new(&v, 1, 0, BIG / 2 + 1, 2));
        refused(move || _ = T::new(&v, 1, 0, 1, BIG / 2 + 1));
        refused(move || _ = T::new(&v, 2, BIG - 1, 1, 1));
        refused(move || _ = TableMut::<u8, 8>::new(&mut { v }, 2, 16, 1));
        // what is taken from it
        let t = move || T::new(Box::leak(Box::new(v)), 3, 8, 3, 1);
        refused(move || _ = t().rows::<2>(2, 3, 1));
        refused(move || _ = t().rows::<1>(3, 3, 1));
        refused(move || _ = t().rows::<0>(0, 3, 1));
        refused(move || _ = t().rows::<1>(0, 4, 1));
        refused(move || _ = t().rows::<1>(0, 3, 2));
        refused(move || _ = T::new(&[], 0, 8, 1, 1).rows::<1>(0, 1, 1));
        refused(move || _ = t().rows::<3>(0, 3, 1).group(3));
        refused(move || _ = t().rows::<2>(0, 3, 1).group(0).at(2, 0));
        refused(move || _ = t().rows::<2>(0, 3, 1).group(0).at(0, 1));
        refused(move || _ = TableMut::<u8, 2>::new(&mut { v }, 3, 8, 3).rows::<2>(2));
        refused(move || _ = TableMut::<u8, 2>::new(&mut { v }, 3, 8, 3).rows::<2>(1).at(0, 3));
        refused(move || _ = array::<_, 24>(&v));
        refused(move || _ = array_mut::<_, 24>(&mut { v }));
    }
}
