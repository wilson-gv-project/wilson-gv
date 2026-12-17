from wilson_suite.wilson_experiment.experiment_abstractions import (make_gaussian_pulse, ElectricField, SpecDetector,
                                                                    ScanObject, SpecScan, VibExperiment)


# A CARS-style experiment with three pulses, scanning the carrier frequency of one (w.r.t. the other)
def cars_3_pulse():

    pulse_uvvis_1 = make_gaussian_pulse(tc=0.0, cf=15000.0, dev=50.0, maxstr=1.0e-5,
                                        wv=(0.0, 0.0, 1.0), pol=(1.0, 0.0, 0.0), id=1)

    pulse_uvvis_2 = make_gaussian_pulse(tc=0.0, cf=15000.0, dev=50.0, maxstr=1.0e-5,
                                        wv=(0.0, 0.0, 1.0), pol=(1.0, 0.0, 0.0), id=2)

    pulse_uvvis_3 = make_gaussian_pulse(tc=400.0, cf=15000.0, dev=100.0, maxstr=1.0e-5,
                                        wv=(0.0, 0.0, 1.0), pol=(1.0, 0.0, 0.0), id=3)

    pulses = (pulse_uvvis_1, pulse_uvvis_2, pulse_uvvis_3)

    field = ElectricField(pulses)

    scan_obj_a = ScanObject('pulse', 'cf', id=2, coeff=1.0)
    scan_range_a = [5.0 * i for i in range(600)]
    scan_a = SpecScan(scan_objs=(scan_obj_a,), range=scan_range_a)

    detector = SpecDetector(detection_method='int',
                            detection_polarization=(1.0, 0.0, 0.0),
                            detection_limited_to='only_specified',
                            interaction_filter=[[-1, 2, 3]])

    return VibExperiment(field=field,
                            detector=detector,
                            scans=(scan_a,),
                            tol_n_dev_t=2.0,
                            tol_n_dev_w=2.0,
                            thres_waiting_time=600.0)