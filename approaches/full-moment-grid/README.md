# Full-moment grid

This experiment extends the fixed analytic moment grid with the full symmetric
second-moment tensor. Each cell stores exact area and centroid in one `RGB8`
texture and normalized `xx`, `yy`, and `xy` moments in a second `RGB8` texture.
The mip hierarchy propagates all six values analytically.

The shader fits the general quadratic density
`a + bx·x + by·y + cx·(x²−1/12) + cy·(y²−1/12) + cxy·xy`.
Every coefficient follows directly from the stored moments, and its integral
over the rectangular pixel/cell intersection is closed form. This retains the
fixed 5×5 neighbourhood and avoids outline evaluation in the fragment shader.

Unlike the radial second-moment variant, the tensor can distinguish horizontal,
vertical, and diagonal energy spread. The cost is a second texture fetch for
each visited cell and two additional 8-bit channels.

## Measured result

On the 9,213-glyph DejaVu benchmark it scores 5.316 reference MAE at 1.283 ms
GPU p50 and uses 1,625.5 KiB. The radial variant scores 5.527/1.188 ms at
1,369.5 KiB. At 8 px the full tensor reaches 6.034 MAE in 0.655 ms, and its
six-font aggregate of 7.453/82 nearly matches the dense SAT's 7.431/76 at one
third of the memory. Focused 192–768 px edge MAE is 3.071–6.833, a substantial
improvement over the radial variant's 7.519–15.433 range.
