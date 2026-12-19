/*
 * Mini-JEPA Hardware-in-the-Loop Firmware for ATxmega256A3BU Xplained
 *
 * Peripherals (100% onboard, zero external wiring!):
 *   - Native USB CDC ACM (virtual COM port via Windows usbser.sys)
 *   - Hardware PWM on PE4 (TCE1 CCA, ~1.46 kHz, 0..255) -> onboard LCD backlight FET
 *     (also mirrored on PC0 / J1 Pin 1 if an external LED is ever attached)
 *   - 12-bit ADCA (Vref = VCC/1.6 = 2.06 V):
 *       PA0 = Onboard TEMT6000 ambient light sensor (main plant output)
 *       PA1 = Onboard Murata NTC thermistor
 *       PA2 = Onboard RC filter output
 *       PA4, PA5, PA6 = Floating/expansion ADC inputs on J2 (real hardware noise)
 *   - Status LEDs:
 *       PD4 (red)    = heartbeat (~1 Hz)
 *       PR0 (LED0)   = turns ON when USB Reset is seen, toggles on each PC command
 *       PR1 (LED1)   = turns ON when USB CDC is configured by Windows
 */

#define F_CPU 32000000UL

#include <avr/io.h>
#include <avr/pgmspace.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <util/delay.h>

/* -------------------------------------------------------------------------
 * Helpers: NVM production calibration row read
 * ------------------------------------------------------------------------- */
static uint8_t read_calib_byte(uint8_t index) {
    uint8_t val;
    NVM.CMD = NVM_CMD_READ_CALIB_ROW_gc;
    val = pgm_read_byte(index);
    NVM.CMD = NVM_CMD_NO_OPERATION_gc;
    return val;
}

/* -------------------------------------------------------------------------
 * Clock setup: RC32M (32 MHz via internal 32kHz DFLL) -> CPU=32MHz,
 *              PLL = (RC32M / 4) * 6 = 48 MHz -> USB=48MHz
 * ------------------------------------------------------------------------- */
static void clock_init(void) {
    /* Start internal 32.768 kHz and 32 MHz oscillators */
    OSC.CTRL |= OSC_RC32KEN_bm | OSC_RC32MEN_bm;
    while (!(OSC.STATUS & OSC_RC32KRDY_bm)) {}
    while (!(OSC.STATUS & OSC_RC32MRDY_bm)) {}

    /* Calibrate RC32M to exact 32.000 MHz using RC32K */
    OSC.DFLLCTRL = OSC_RC32MCREF_RC32K_gc;
    DFLLRC32M.CTRL = DFLL_ENABLE_bm;

    /* Switch CPU to 32 MHz */
    CCP = CCP_IOREG_gc;
    CLK.PSCTRL = CLK_PSADIV_1_gc | CLK_PSBCDIV_1_1_gc;
    CCP = CCP_IOREG_gc;
    CLK.CTRL = CLK_SCLKSEL_RC32M_gc;

    /* Configure PLL: source = RC32M / 4 (8 MHz), factor = 6 -> 48 MHz */
    OSC.PLLCTRL = OSC_PLLSRC_RC32M_gc | (6 << OSC_PLLFAC_gp);
    OSC.CTRL |= OSC_PLLEN_bm;
    while (!(OSC.STATUS & OSC_PLLRDY_bm)) {}

    /* Feed 48 MHz PLL directly to USB peripheral */
    CLK.USBCTRL = CLK_USBSRC_PLL_gc | CLK_USBPSDIV_1_gc | CLK_USBSEN_bm;
}

/* -------------------------------------------------------------------------
 * Hardware PWM on PC0 (J1 Pin 1, TCC0 CCA) + onboard LEDs (PR0, PR1)
 * ------------------------------------------------------------------------- */
static uint8_t g_pwm = 0;

static void io_pwm_init(void) {
    /* Onboard yellow LED0 (PR0), LED1 (PR1) and red status LED (PD4), active-low */
    PORTR.DIRSET = PIN0_bm | PIN1_bm;
    PORTR.OUTSET = PIN0_bm | PIN1_bm;
    PORTD.DIRSET = PIN4_bm;
    PORTD.OUTSET = PIN4_bm;

    /* Make sure USB D-/D+ (PD6/PD7) are clean inputs */
    PORTD.DIRCLR = PIN6_bm | PIN7_bm;

    /* Onboard LCD backlight FET on PE4 -> TCE1 CCA single-slope PWM (~1.46 kHz) */
    PORTE.DIRSET = PIN4_bm;
    TCE1.CTRLB = TC1_CCAEN_bm | TC_WGMODE_SS_gc;
    TCE1.PER = 255;
    TCE1.CCA = 100; /* ~40% on startup so it is visibly lit */
    TCE1.CTRLA = TC_CLKSEL_DIV64_gc;

    /* Also mirror PWM on PC0 (J1 Pin 1, TCC0 CCA) */
    PORTC.DIRSET = PIN0_bm;
    TCC0.CTRLB = TC0_CCAEN_bm | TC_WGMODE_SS_gc;
    TCC0.PER = 255;
    TCC0.CCA = 100;
    TCC0.CTRLA = TC_CLKSEL_DIV64_gc;
    g_pwm = 100;
}

static void set_pwm(uint8_t val) {
    g_pwm = val;
    TCE1.CCABUF = val;
    TCC0.CCABUF = val;
}

/* -------------------------------------------------------------------------
 * 12-bit ADCA on PORTA:
 *   - PA0 (light sensor): DIFFWGAIN 16x vs PAD GND with Vref=INT1V (1.0 V)
 *     -> ~0.0305 mV/LSB, amplifies weak side-light from LCD backlight by 16x!
 *   - PA1..PA6: standard unsigned single-ended with Vref=VCC/1.6 (~2.06 V)
 * ------------------------------------------------------------------------- */
static void adc_init(void) {
    ADCA.CALL = read_calib_byte(offsetof(NVM_PROD_SIGNATURES_t, ADCACAL0));
    ADCA.CALH = read_calib_byte(offsetof(NVM_PROD_SIGNATURES_t, ADCACAL1));
    ADCA.PRESCALER = ADC_PRESCALER_DIV128_gc;
    ADCA.CTRLA = ADC_ENABLE_bm;
}

static uint16_t adc_read_light_pga(void) {
    ADCA.CTRLB = ADC_CONMODE_bm | ADC_RESOLUTION_12BIT_gc; /* signed 12-bit */
    ADCA.REFCTRL = ADC_REFSEL_INT1V_gc | ADC_BANDGAP_bm;   /* internal 1.0 V */
    ADCA.CH0.CTRL = ADC_CH_INPUTMODE_DIFFWGAIN_gc | ADC_CH_GAIN_16X_gc;
    ADCA.CH0.MUXCTRL = ADC_CH_MUXPOS_PIN0_gc | ADC_CH_MUXNEG_GND_MODE4_gc;

    /* Settle after ref/gain switch */
    for (uint8_t k = 0; k < 4; k++) {
        ADCA.CH0.INTFLAGS = ADC_CH_CHIF_bm;
        ADCA.CH0.CTRL |= ADC_CH_START_bm;
        while (!(ADCA.CH0.INTFLAGS & ADC_CH_CHIF_bm)) {}
    }

    /* Integrate 64 samples evenly over ~10 ms (1 full 100 Hz mains-lighting cycle) */
    int32_t sum = 0;
    for (uint8_t i = 0; i < 64; i++) {
        ADCA.CH0.INTFLAGS = ADC_CH_CHIF_bm;
        ADCA.CH0.CTRL |= ADC_CH_START_bm;
        while (!(ADCA.CH0.INTFLAGS & ADC_CH_CHIF_bm)) {}
        sum += (int16_t)ADCA.CH0.RES;
        _delay_us(120);
    }
    int32_t avg = sum >> 6;
    if (avg < 0) avg = 0;
    return (uint16_t)avg;
}

static uint16_t adc_read_ch(uint8_t pin) {
    ADCA.CTRLB = ADC_RESOLUTION_12BIT_gc; /* unsigned 12-bit */
    ADCA.REFCTRL = ADC_REFSEL_INTVCC_gc;  /* VCC / 1.6 (~2.06 V) */
    ADCA.CH0.CTRL = ADC_CH_INPUTMODE_SINGLEENDED_gc;
    ADCA.CH0.MUXCTRL = (uint8_t)(pin << 3);

    /* Discard first conversion after mux/ref switch */
    ADCA.CH0.INTFLAGS = ADC_CH_CHIF_bm;
    ADCA.CH0.CTRL |= ADC_CH_START_bm;
    while (!(ADCA.CH0.INTFLAGS & ADC_CH_CHIF_bm)) {}

    uint32_t sum = 0;
    for (uint8_t i = 0; i < 4; i++) {
        ADCA.CH0.INTFLAGS = ADC_CH_CHIF_bm;
        ADCA.CH0.CTRL |= ADC_CH_START_bm;
        while (!(ADCA.CH0.INTFLAGS & ADC_CH_CHIF_bm)) {}
        sum += ADCA.CH0.RES;
    }
    return (uint16_t)(sum >> 2);
}

/* -------------------------------------------------------------------------
 * Minimal USB CDC ACM stack (Polling mode, EP0 Control + EP1 INT + EP2 Bulk)
 * ------------------------------------------------------------------------- */
typedef struct __attribute__((packed)) {
    uint8_t bmRequestType;
    uint8_t bRequest;
    uint16_t wValue;
    uint16_t wIndex;
    uint16_t wLength;
} usb_setup_t;

static volatile struct __attribute__((aligned(16))) {
    USB_EP_t ep0_out;
    USB_EP_t ep0_in;
    USB_EP_t ep1_out;
    USB_EP_t ep1_in;
    USB_EP_t ep2_out;
    USB_EP_t ep2_in;
} ep_table;

static uint8_t ep0_out_buf[64];
static uint8_t ep0_in_buf[64];
static uint8_t ep2_out_buf[64];
static uint8_t ep2_in_buf[64];

static uint8_t usb_configured = 0;
static uint8_t pending_addr = 0;
static uint8_t ep0_expect_line_coding = 0;

static const uint8_t *ep0_tx_ptr = NULL;
static uint8_t ep0_tx_is_progmem = 0;
static uint16_t ep0_tx_rem = 0;
static uint8_t ep0_need_zlp = 0;

static uint8_t line_coding[7] = {
    0x00, 0xC2, 0x01, 0x00, /* 115200 baud */
    0x00,                   /* 1 stop bit */
    0x00,                   /* no parity */
    0x08                    /* 8 data bits */
};

/* USB Descriptors (CDC ACM, Windows 10/11 loads built-in usbser.sys automatically) */
static const uint8_t PROGMEM dev_desc[18] = {
    18, 0x01,       /* bLength, DEVICE */
    0x00, 0x02,     /* USB 2.0 */
    0x02, 0x00, 0x00, /* Class=CDC, SubClass=0, Protocol=0 */
    64,             /* bMaxPacketSize0 */
    0xEB, 0x03,     /* idVendor = 0x03EB (Atmel) */
    0x04, 0x24,     /* idProduct = 0x2404 (CDC Virtual COM) */
    0x00, 0x01,     /* bcdDevice 1.00 */
    1, 2, 0,        /* iManufacturer, iProduct, iSerialNumber */
    1               /* bNumConfigurations */
};

static const uint8_t PROGMEM cfg_desc[67] = {
    /* Configuration Descriptor (9) */
    9, 0x02, 67, 0, 2, 1, 0, 0x80, 100,
    /* Interface 0: CDC Communication (9) */
    9, 0x04, 0, 0, 1, 0x02, 0x02, 0x01, 0,
    /* CDC Header Functional Descriptor (5) */
    5, 0x24, 0x00, 0x10, 0x01,
    /* CDC Call Management Functional Descriptor (5) */
    5, 0x24, 0x01, 0x00, 1,
    /* CDC ACM Functional Descriptor (4) */
    4, 0x24, 0x02, 0x02,
    /* CDC Union Functional Descriptor (5) */
    5, 0x24, 0x06, 0, 1,
    /* Endpoint 1 IN: Interrupt Notification (7) */
    7, 0x05, 0x81, 0x03, 8, 0, 16,
    /* Interface 1: CDC Data (9) */
    9, 0x04, 1, 0, 2, 0x0A, 0x00, 0x00, 0,
    /* Endpoint 2 OUT: Bulk RX (7) */
    7, 0x05, 0x02, 0x02, 64, 0, 0,
    /* Endpoint 2 IN: Bulk TX (7) */
    7, 0x05, 0x82, 0x02, 64, 0, 0
};

static const uint8_t PROGMEM str_lang[4] = { 4, 0x03, 0x09, 0x04 };
static const uint8_t PROGMEM str_mfr[12] = { 12, 0x03, 'J',0, 'E',0, 'P',0, 'A',0, ' ',0 };
static const uint8_t PROGMEM str_prod[30] = {
    30, 0x03, 'X',0,'M',0,'E',0,'G',0,'A',0,'-',0,'J',0,'E',0,'P',0,'A',0,'-',0,'H',0,'I',0,'L',0
};

static void ep0_arm_out(void) {
    ep_table.ep0_out.DATAPTR = (uint16_t)ep0_out_buf;
    ep_table.ep0_out.CNT = 0;
    ep_table.ep0_out.STATUS &= ~(USB_EP_BUSNACK0_bm | USB_EP_TRNCOMPL0_bm | USB_EP_SETUP_bm | USB_EP_OVF_bm);
}

static void ep0_send_next(void) {
    uint8_t n = (ep0_tx_rem > 64) ? 64 : (uint8_t)ep0_tx_rem;
    if (n > 0) {
        if (ep0_tx_is_progmem) {
            memcpy_P(ep0_in_buf, ep0_tx_ptr, n);
        } else {
            memcpy(ep0_in_buf, ep0_tx_ptr, n);
        }
        ep0_tx_ptr += n;
        ep0_tx_rem -= n;
    }
    ep_table.ep0_in.DATAPTR = (uint16_t)ep0_in_buf;
    ep_table.ep0_in.CNT = n;
    ep_table.ep0_in.STATUS &= ~(USB_EP_BUSNACK0_bm | USB_EP_TRNCOMPL0_bm | USB_EP_UNF_bm);
}

static void ep0_start_tx(const uint8_t *src, uint16_t len, uint16_t req_len, uint8_t is_pgm) {
    if (len > req_len) len = req_len;
    ep0_tx_ptr = src;
    ep0_tx_rem = len;
    ep0_tx_is_progmem = is_pgm;
    ep0_need_zlp = (len < req_len) && ((len & 63) == 0);
    ep0_send_next();
}

static void ep0_send_zlp(void) {
    ep0_tx_ptr = NULL;
    ep0_tx_rem = 0;
    ep0_need_zlp = 0;
    ep_table.ep0_in.DATAPTR = (uint16_t)ep0_in_buf;
    ep_table.ep0_in.CNT = 0;
    ep_table.ep0_in.STATUS &= ~(USB_EP_BUSNACK0_bm | USB_EP_TRNCOMPL0_bm | USB_EP_UNF_bm);
}

static void ep0_stall(void) {
    ep_table.ep0_out.CTRL |= USB_EP_STALL_bm;
    ep_table.ep0_in.CTRL |= USB_EP_STALL_bm;
}

static void usb_reset_endpoints(void) {
    memset((void *)&ep_table, 0, sizeof(ep_table));
    usb_configured = 0;
    pending_addr = 0;
    ep0_expect_line_coding = 0;
    ep0_tx_rem = 0;
    ep0_need_zlp = 0;
    USB.ADDR = 0;

    ep_table.ep0_out.CTRL = USB_EP_TYPE_CONTROL_gc | USB_EP_BUFSIZE_64_gc;
    ep_table.ep0_out.DATAPTR = (uint16_t)ep0_out_buf;
    ep_table.ep0_out.STATUS = 0; /* ready to receive SETUP */

    ep_table.ep0_in.CTRL = USB_EP_TYPE_CONTROL_gc | USB_EP_BUFSIZE_64_gc;
    ep_table.ep0_in.DATAPTR = (uint16_t)ep0_in_buf;
    ep_table.ep0_in.STATUS = USB_EP_BUSNACK0_bm;

    ep_table.ep1_in.CTRL = USB_EP_TYPE_BULK_gc | USB_EP_BUFSIZE_8_gc;
    ep_table.ep1_in.STATUS = USB_EP_BUSNACK0_bm;

    ep_table.ep2_out.CTRL = USB_EP_TYPE_BULK_gc | USB_EP_BUFSIZE_64_gc;
    ep_table.ep2_out.DATAPTR = (uint16_t)ep2_out_buf;
    ep_table.ep2_out.STATUS = 0; /* ready to receive data */

    ep_table.ep2_in.CTRL = USB_EP_TYPE_BULK_gc | USB_EP_BUFSIZE_64_gc;
    ep_table.ep2_in.DATAPTR = (uint16_t)ep2_in_buf;
    ep_table.ep2_in.STATUS = USB_EP_BUSNACK0_bm;

    PORTR.OUTSET = PIN1_bm; /* LED1 OFF until configured */
}

static void usb_init(void) {
    USB.CTRLA = 0;
    USB.CTRLB = 0;
    USB.CAL0 = read_calib_byte(offsetof(NVM_PROD_SIGNATURES_t, USBCAL0));
    USB.CAL1 = read_calib_byte(offsetof(NVM_PROD_SIGNATURES_t, USBCAL1));
    USB.EPPTR = (uint16_t)&ep_table;
    usb_reset_endpoints();
    USB.INTCTRLA = USB_BUSEVIE_bm;
    USB.INTCTRLB = USB_TRNIE_bm | USB_SETUPIE_bm;
    USB.CTRLA = USB_ENABLE_bm | USB_SPEED_bm | 2; /* Full-Speed, MAXEP = 2 */
    _delay_ms(20);
    USB.CTRLB = USB_ATTACH_bm;
}

static void handle_setup(void) {
    usb_setup_t req;
    memcpy(&req, ep0_out_buf, sizeof(req));

    /* Clear SETUP flag before acting */
    ep_table.ep0_out.STATUS &= ~(USB_EP_SETUP_bm | USB_EP_TRNCOMPL0_bm);
    ep_table.ep0_in.STATUS |= USB_EP_BUSNACK0_bm;
    ep_table.ep0_in.STATUS &= ~USB_EP_TRNCOMPL0_bm;
    ep0_expect_line_coding = 0;

    if ((req.bmRequestType & 0x60) == 0x00) {
        /* Standard requests */
        switch (req.bRequest) {
            case 0x00: { /* GET_STATUS */
                static const uint8_t zero2[2] = { 0, 0 };
                ep0_start_tx(zero2, 2, req.wLength, 0);
                ep0_arm_out();
                return;
            }
            case 0x05: /* SET_ADDRESS */
                pending_addr = (uint8_t)(req.wValue & 0x7F);
                ep0_send_zlp();
                ep0_arm_out();
                return;
            case 0x06: { /* GET_DESCRIPTOR */
                uint8_t dtype = (uint8_t)(req.wValue >> 8);
                uint8_t didx = (uint8_t)(req.wValue & 0xFF);
                if (dtype == 0x01) {
                    ep0_start_tx(dev_desc, sizeof(dev_desc), req.wLength, 1);
                } else if (dtype == 0x02) {
                    ep0_start_tx(cfg_desc, sizeof(cfg_desc), req.wLength, 1);
                } else if (dtype == 0x03) {
                    if (didx == 0) ep0_start_tx(str_lang, sizeof(str_lang), req.wLength, 1);
                    else if (didx == 1) ep0_start_tx(str_mfr, sizeof(str_mfr), req.wLength, 1);
                    else if (didx == 2) ep0_start_tx(str_prod, sizeof(str_prod), req.wLength, 1);
                    else { ep0_stall(); ep0_arm_out(); return; }
                } else {
                    ep0_stall();
                    ep0_arm_out();
                    return;
                }
                ep0_arm_out();
                return;
            }
            case 0x08: /* GET_CONFIGURATION */
                ep0_start_tx(&usb_configured, 1, req.wLength, 0);
                ep0_arm_out();
                return;
            case 0x09: /* SET_CONFIGURATION */
                usb_configured = (uint8_t)(req.wValue & 0xFF);
                if (usb_configured) {
                    ep_table.ep2_out.STATUS &= ~USB_EP_TOGGLE_bm;
                    ep_table.ep2_in.STATUS &= ~USB_EP_TOGGLE_bm;
                    PORTR.OUTCLR = PIN1_bm; /* LED1 ON */
                } else {
                    PORTR.OUTSET = PIN1_bm;
                }
                ep0_send_zlp();
                ep0_arm_out();
                return;
            default:
                ep0_stall();
                ep0_arm_out();
                return;
        }
    } else if ((req.bmRequestType & 0x60) == 0x20) {
        /* CDC Class requests */
        switch (req.bRequest) {
            case 0x20: /* SET_LINE_CODING (7 bytes follow on EP0 OUT) */
                ep0_expect_line_coding = 1;
                ep0_arm_out();
                return;
            case 0x21: /* GET_LINE_CODING */
                ep0_start_tx(line_coding, 7, req.wLength, 0);
                ep0_arm_out();
                return;
            case 0x22: /* SET_CONTROL_LINE_STATE */
                ep0_send_zlp();
                ep0_arm_out();
                return;
            default:
                ep0_stall();
                ep0_arm_out();
                return;
        }
    }

    ep0_stall();
    ep0_arm_out();
}

static void usb_send_str(const char *s, uint8_t len) {
    if (!usb_configured || len == 0) return;
    /* Wait briefly for previous TX to complete */
    uint16_t timeout = 60000;
    while (!(ep_table.ep2_in.STATUS & USB_EP_BUSNACK0_bm) && --timeout) {}
    if (!timeout) return;
    if (len > 63) len = 63;
    memcpy(ep2_in_buf, s, len);
    ep_table.ep2_in.DATAPTR = (uint16_t)ep2_in_buf;
    ep_table.ep2_in.CNT = len;
    ep_table.ep2_in.STATUS &= ~(USB_EP_BUSNACK0_bm | USB_EP_TRNCOMPL0_bm | USB_EP_UNF_bm);
}

/* -------------------------------------------------------------------------
 * Minimal decimal formatting (no stdio printf bloat) & command parser
 * ------------------------------------------------------------------------- */
static char *append_u16(char *p, uint16_t v) {
    char tmp[6];
    uint8_t n = 0;
    if (v == 0) { *p++ = '0'; return p; }
    while (v > 0) { tmp[n++] = (char)('0' + (v % 10)); v /= 10; }
    while (n > 0) { *p++ = tmp[--n]; }
    return p;
}

static void send_telemetry(void) {
    uint16_t a0 = adc_read_light_pga(); /* PA0: Ambient light TEMT6000 (16x PGA, 1V ref) */
    uint16_t a1 = adc_read_ch(1);       /* PA1: NTC temperature */
    uint16_t a2 = adc_read_ch(2); /* PA2: Onboard RC filter */
    uint16_t a4 = adc_read_ch(4); /* PA4: J2 ADC4 */
    uint16_t a5 = adc_read_ch(5); /* PA5: J2 ADC5 */
    uint16_t a6 = adc_read_ch(6); /* PA6: J2 ADC6 */

    char out[60];
    char *p = out;
    *p++ = 'Y'; *p++ = ' ';
    p = append_u16(p, g_pwm); *p++ = ',';
    p = append_u16(p, a0);    *p++ = ',';
    p = append_u16(p, a1);    *p++ = ',';
    p = append_u16(p, a2);    *p++ = ',';
    p = append_u16(p, a4);    *p++ = ',';
    p = append_u16(p, a5);    *p++ = ',';
    p = append_u16(p, a6);    *p++ = '\n';

    usb_send_str(out, (uint8_t)(p - out));
}

static char cmd_buf[32];
static uint8_t cmd_len = 0;

static void process_line(void) {
    cmd_buf[cmd_len] = '\0';
    if (cmd_len == 0) return;

    PORTR.OUTTGL = PIN0_bm; /* blink LED0 on each command */

    if (cmd_buf[0] == 'U' || cmd_buf[0] == 'u') {
        uint16_t val = 0;
        uint8_t i = 1;
        while (cmd_buf[i] == ' ') i++;
        while (cmd_buf[i] >= '0' && cmd_buf[i] <= '9') {
            val = (uint16_t)(val * 10 + (cmd_buf[i] - '0'));
            i++;
        }
        if (val > 255) val = 255;
        set_pwm((uint8_t)val);
        send_telemetry();
    } else if (cmd_buf[0] == 'R' || cmd_buf[0] == 'r' || cmd_buf[0] == '?') {
        send_telemetry();
    }
}

static void usb_poll(void) {
    /* Handle USB bus reset */
    if (USB.INTFLAGSACLR & USB_RSTIF_bm) {
        USB.INTFLAGSACLR = USB_RSTIF_bm;
        usb_reset_endpoints();
        PORTR.OUTCLR = PIN0_bm; /* LED0 ON -> proves USB cable data lines work! */
        return;
    }

    /* EP0 SETUP packet */
    if (ep_table.ep0_out.STATUS & USB_EP_SETUP_bm) {
        handle_setup();
    } else if (ep_table.ep0_out.STATUS & USB_EP_TRNCOMPL0_bm) {
        ep_table.ep0_out.STATUS &= ~USB_EP_TRNCOMPL0_bm;
        if (ep0_expect_line_coding) {
            uint16_t cnt = ep_table.ep0_out.CNT & 0x03FF;
            if (cnt >= 7) memcpy(line_coding, ep0_out_buf, 7);
            ep0_expect_line_coding = 0;
            ep0_send_zlp();
        }
        ep0_arm_out();
    }

    /* EP0 IN complete */
    if (ep_table.ep0_in.STATUS & USB_EP_TRNCOMPL0_bm) {
        ep_table.ep0_in.STATUS &= ~USB_EP_TRNCOMPL0_bm;
        if (pending_addr) {
            USB.ADDR = pending_addr;
            pending_addr = 0;
        } else if (ep0_tx_rem > 0 || ep0_need_zlp) {
            if (ep0_tx_rem == 0) ep0_need_zlp = 0;
            ep0_send_next();
        }
    }

    /* EP2 OUT: incoming serial bytes from PC */
    if (ep_table.ep2_out.STATUS & USB_EP_TRNCOMPL0_bm) {
        uint16_t cnt = ep_table.ep2_out.CNT & 0x03FF;
        for (uint16_t i = 0; i < cnt; i++) {
            char c = (char)ep2_out_buf[i];
            if (c == '\n' || c == '\r') {
                if (cmd_len > 0) {
                    process_line();
                    cmd_len = 0;
                }
            } else if (cmd_len < sizeof(cmd_buf) - 1) {
                cmd_buf[cmd_len++] = c;
            }
        }
        ep_table.ep2_out.DATAPTR = (uint16_t)ep2_out_buf;
        ep_table.ep2_out.CNT = 0;
        ep_table.ep2_out.STATUS &= ~(USB_EP_BUSNACK0_bm | USB_EP_TRNCOMPL0_bm | USB_EP_OVF_bm);
    }
}

int main(void) {
    clock_init();
    io_pwm_init();
    adc_init();
    usb_init();

    uint32_t hb = 0;
    while (1) {
        usb_poll();
        if (++hb >= 300000UL) {
            hb = 0;
            PORTD.OUTTGL = PIN4_bm; /* heartbeat on red status LED */
        }
    }
}
