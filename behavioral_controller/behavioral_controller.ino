// IMPORTS
#include <avr/wdt.h>

#include "config.h"
#include "state.h"
#include "comms.h"
#include "fsm.h"

// MAIN
void setup() {
    MCUSR = 0;
    wdt_disable();

    pinMode(POWER_EN, OUTPUT);
    digitalWrite(POWER_EN, LOW);

    pinMode(RECORD_TTL, OUTPUT);
    digitalWrite(RECORD_TTL, LOW);
    pinMode(EVENT_TTL, OUTPUT);
    digitalWrite(EVENT_TTL, LOW);

    Serial.begin(BAUDRATE);
    randomSeed(analogRead(SEED_PIN));

    parseFlushCommand();

    if (session_cfg.flush) {
        digitalWrite(POWER_EN, HIGH);
        delay(100);

        spout.init(0);
        spout.flush(10000);

        logger.write("R");
        Serial.flush();

        delay(100);
        digitalWrite(POWER_EN, LOW);

        wdt_enable(WDTO_15MS);
        while (1) {}
    }

    waitForHandshake();

    unsigned long engage_us = (unsigned long)(session_cfg.engage_ms * 1000.0f);
    unsigned long release_us = (unsigned long)(session_cfg.release_ms * 1000.0f);
    unsigned long pulse_us = (unsigned long)(session_cfg.pulse_ms * 1000.0f);

    digitalWrite(POWER_EN, HIGH);
    delay(100);

    brake.init(engage_us, release_us);
    brake.engage();

    String side = (session_cfg.side == 'R') ? "R" : "L";
    speaker.init(side);

    spout.init(pulse_us);

    for (int i = 0; i < 25; i++) {
        spout.flush(10);
        delay(150);
    }

    lick.init(session_cfg.lick_touch_threshold, session_cfg.lick_release_threshold);

    wheel.init(easy_threshold, session_cfg.threshold, trial_cfg.side, session_cfg.reverse);

    parseStartCommand();

    session_state = SessionState::MAIN;
    phase_state = PhaseState::IDLE;
}

void loop() {
    drainSerial();
    brake.update();

    switch (session_state) {
        case SessionState::MAIN: {
            logger.beginLoop();

            switch (session_cfg.phase) {
                case 0: run_phase_0(); break;
                case 1: run_phase_1(); break;
                case 2: run_phase_2(); break;
                case 3: run_phase_3(); break;
                default: run_phase_4_plus(); break;
            }

            logger.sendRaw([] {
                // logger.write(F("[RAW] "), lick.raw());
                logger.write(F("[RAW] "), session_timer.timeElapsed());
            });
            break;
        }

        case SessionState::CLEANUP: {
            raw_enabled = false;

            digitalWrite(RECORD_TTL, LOW);
            digitalWrite(EVENT_TTL, LOW);

            logger.write("S");

            brake.engage();

            phase_timer.reset();
            session_timer.reset();

            delay(500);
            digitalWrite(POWER_EN, LOW);

            for (;;) { delay(1000); }
            break;
        }
    }
}
