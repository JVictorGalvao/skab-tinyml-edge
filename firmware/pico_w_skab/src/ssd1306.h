#ifndef SSD1306_H
#define SSD1306_H

#include <cstdint>

void ssd1306_init();
void ssd1306_clear();
void ssd1306_draw_text(int x, int page_row, const char* text);
void ssd1306_show();

#endif  // SSD1306_H
