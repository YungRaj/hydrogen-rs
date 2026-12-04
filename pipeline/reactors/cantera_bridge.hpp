#pragma once

#include <cstdint>
#include <string>

namespace hydrogen::cantera_bridge {

struct CanteraPfrOutput {
    double ch4_conversion;
    double h2_selectivity;
    double solid_c_selectivity;
    double exit_x_ch4;
    double exit_x_h2;
    double exit_x_c2h4;
};

CanteraPfrOutput run_pfr_isothermal(
    const std::string& mech_path,
    double temperature_k,
    double pressure_pa,
    double residence_time_s,
    double surface_area_vol_ratio,
    uint32_t n_stages);

CanteraPfrOutput run_pbr_isothermal(
    const std::string& mech_path,
    double temperature_k,
    double pressure_pa,
    double residence_time_s,
    double catalyst_area_per_vol,
    double effectiveness_factor,
    uint32_t n_stages);

CanteraPfrOutput run_fluidized_bed(
    const std::string& mech_path,
    double temperature_k,
    double pressure_pa,
    double residence_time_s,
    double surface_area_vol_ratio,
    double bubble_bypass_fraction,
    uint32_t n_stages);

CanteraPfrOutput run_mmbcr(
    const std::string& mech_path,
    double temperature_k,
    double pressure_pa,
    double residence_time_s,
    double interfacial_area_per_vol,
    uint32_t n_cstrs);

}  // namespace hydrogen::cantera_bridge
