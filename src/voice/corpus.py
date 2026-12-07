"""Technical notes. Each fact has a token that appears in its question."""

from __future__ import annotations

DOCS = [
    ("pump-p7", "The torque limit of pump P-7 is 42 Nm. Stop the pump above that torque."),
    ("pump-p3", "Pump P-3 uses seal kit SK-19. The spare kit is in locker L2."),
    ("valve-v4", "Valve V-4 must be open before pump P-7 starts. The handle turns clockwise to open."),
    ("sensor-s12", "Vibration sensor S-12 alarms at 4.5 mm/s on a centrifugal pump."),
    ("sensor-s2", "Temperature sensor S-2 reads degrees Celsius. A reading of 95 C is the warning line for pump P-3."),
    ("bearing-b8", "Bearing B-8 is greased every 30 days with NLGI grade 2 grease."),
    ("filter-f1", "Filter F-1 is changed after 500 running hours or when the pressure drop reaches 0.8 bar."),
    ("motor-m1", "Motor M-1 is a 15 kW unit. Its full-load current is 27 A."),
    ("motor-m2", "Motor M-2 rotates clockwise when viewed from the fan end."),
    ("tank-t9", "Tank T-9 holds 1200 litres. The low-level switch trips at 150 litres."),
    ("pipe-a", "Line A is carbon steel schedule 40. The design pressure is 16 bar."),
    ("pipe-b", "Line B carries condensate. The insulation thickness is 40 mm."),
    ("gauge-g5", "Pressure gauge G-5 is calibrated yearly. The last certificate number is CAL-4481."),
    ("relay-r2", "Relay R-2 trips the feeder when current stays above 32 A for 3 seconds."),
    ("breaker-q1", "Breaker Q-1 is rated 63 A. Reset it only after the fault is cleared."),
    ("plc-1", "PLC rack 1 uses a 24 V DC supply. The backup battery is part BR-2032."),
    ("hmi-1", "The HMI password for operators is not stored here. The screen timeout is 15 minutes."),
    ("estop", "The emergency stop cuts power to motor M-1 and motor M-2. It does not vent tank T-9."),
    ("lockout", "Lockout of pump P-7 uses hasp H-6 and a personal padlock on breaker Q-1."),
    ("ppe", "Hearing protection is required inside the pump room. The posted limit is 85 dB."),
    ("oil-32", "Hydraulic oil ISO VG 32 is used in the small power pack. Do not mix it with VG 46."),
    ("oil-46", "Gearbox oil is ISO VG 46. The gearbox holds 8 litres."),
    ("coupling-c2", "Coupling C-2 is aligned to 0.05 mm radial. Recheck it after a motor change."),
    ("impeller", "The impeller clearance on pump P-3 is 0.3 mm. A larger gap drops the head."),
    ("npsh", "The NPSH required for pump P-7 at the duty point is 3.2 m."),
    ("duty", "The duty point of pump P-7 is 40 m3/h at 28 m head."),
    ("start-seq", "Start sequence: open valve V-4, confirm tank T-9 is above 150 litres, then start pump P-7."),
    ("stop-seq", "Stop sequence: stop pump P-7, then close valve V-4 after the pressure falls."),
    ("alarm-vib", "A vibration alarm on sensor S-12 latches until an operator acknowledges it on the HMI."),
    ("alarm-temp", "A temperature alarm from sensor S-2 at 95 C stops pump P-3."),
    ("spare-motor", "The spare motor for M-1 is tagged SM-15 and stored in aisle 4."),
    ("spare-seal", "Two SK-19 seal kits are the minimum stock for pump P-3."),
    ("torque-wrench", "The torque wrench TW-1 is set to 42 Nm for the pump P-7 coupling bolts."),
    ("bolt-spec", "Coupling bolts on C-2 are M12 grade 8.8. The tightening pattern is crosswise."),
    ("paint", "Repaired pipe on line A is primed, then painted RAL 5015."),
    ("tag", "Equipment tags use the form area-type-number. Pump P-7 is tag U1-P-7."),
    ("shift", "The night shift starts at 22:00. The handover note is written in logbook LB-3."),
    ("logbook", "Logbook LB-3 stays in the control room. Do not remove it from the desk."),
    ("permit", "Hot work on line A needs permit HW-line-A and a fire watch for 30 minutes after."),
    ("gas", "The area around tank T-9 is not a confined space. The pit beside it is."),
    ("pit", "Entry to the condensate pit requires a gas test and a standby person."),
    ("light", "Emergency lighting in the pump room holds for 90 minutes."),
    ("radio", "Maintenance radios use channel 3. Channel 1 is for the control room."),
    ("vendor", "Pump P-7 was supplied under purchase order PO-1788."),
    ("drawing", "The piping drawing for line A is PID-14 revision C."),
    ("revision", "PID-14 revision C replaced revision B on 2024-04-02."),
    ("gasket", "Flanges on line A use a spiral-wound gasket, class 150."),
    ("winter", "Trace heating on line B is enabled below 5 C ambient."),
]


def questions() -> list[tuple[str, str]]:
    """A question and the document id whose fact answers it."""
    mapping = {
        "pump-p7": "What is the torque limit of pump P-7?",
        "pump-p3": "Which seal kit does pump P-3 use?",
        "valve-v4": "Which way does valve V-4 turn to open?",
        "sensor-s12": "At what vibration does sensor S-12 alarm?",
        "sensor-s2": "What temperature warning does sensor S-2 use?",
        "bearing-b8": "How often is bearing B-8 greased?",
        "filter-f1": "When is filter F-1 changed?",
        "motor-m1": "What is the full-load current of motor M-1?",
        "tank-t9": "How many litres does tank T-9 hold?",
        "gauge-g5": "What is the certificate number for gauge G-5?",
        "relay-r2": "When does relay R-2 trip?",
        "breaker-q1": "What is the rating of breaker Q-1?",
        "npsh": "What NPSH does pump P-7 require?",
        "duty": "What is the duty point of pump P-7?",
        "start-seq": "When do you confirm tank T-9 is above 150 litres?",
        "lockout": "Where is hasp H-6 used?",
        "coupling-c2": "What is the radial alignment limit for coupling C-2?",
        "drawing": "Which revision of PID-14 is current?",
        "vendor": "Which purchase order supplied pump P-7?",
        "winter": "When is trace heating on line B enabled?",
    }
    return [(text, doc_id) for doc_id, text in mapping.items()]


def reviewed_questions() -> list[tuple[str, str]]:
    """Additional questions written from the notes, not from the original twenty."""
    mapping = {
        "motor-m2": "Which way does motor M-2 rotate from the fan end?",
        "pipe-a": "What design pressure is line A rated for?",
        "pipe-b": "How thick is the insulation on the condensate line?",
        "plc-1": "What supply voltage does PLC rack 1 use?",
        "hmi-1": "How long before the operator screen times out?",
        "estop": "Does pressing the emergency stop vent tank T-9?",
        "ppe": "What noise limit is posted for the pump room?",
        "oil-32": "Which oil grade goes in the small hydraulic power pack?",
        "oil-46": "How much oil does the gearbox hold?",
        "impeller": "What impeller clearance is set on pump P-3?",
        "stop-seq": "In the stop sequence, when is valve V-4 closed?",
        "alarm-vib": "Where is a latched vibration alarm acknowledged?",
        "spare-motor": "Where is spare motor SM-15 stored?",
        "torque-wrench": "What torque is wrench TW-1 set to for the P-7 coupling bolts?",
        "bolt-spec": "What size and grade are the C-2 coupling bolts?",
        "paint": "Which RAL colour is used on repaired line A pipe?",
        "tag": "What equipment tag is assigned to pump P-7?",
        "shift": "What time does the night shift start?",
        "permit": "How long must the fire watch stay after hot work on line A?",
        "gas": "Is the area around tank T-9 classed as a confined space?",
        "pit": "What checks are required before entering the condensate pit?",
        "light": "How long does the pump-room emergency lighting last?",
        "radio": "Which channel do the maintenance radios use?",
        "gasket": "What gasket is fitted on line A flanges?",
        "logbook": "Where is logbook LB-3 kept?",
    }
    return [(text, doc_id) for doc_id, text in mapping.items()]


def unanswerable_questions() -> list[str]:
    return [
        "What is the canteen wifi password?",
        "Who is the plant manager on duty today?",
        "What is the spare-parts price of pump P-7?",
    ]
