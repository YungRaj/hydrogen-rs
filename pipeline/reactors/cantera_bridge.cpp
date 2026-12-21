#include "pipeline/reactors/cantera_bridge.hpp"

#include <cantera/zerodim.h>
#include <cantera/base/Solution.h>
#include <cantera/thermo/SurfPhase.h>
#include <cantera/kinetics/InterfaceKinetics.h>

#include <algorithm>
#include <cmath>
#include <memory>

namespace hydrogen::cantera_bridge {

namespace {

CanteraPfrOutput run_staged_surface_reactors(
    const std::string& mech_path,
    double temperature_k,
    double pressure_pa,
    double residence_time_s,
    double effective_area_per_vol,
    uint32_t n_stages) {
    auto gas_sol = Cantera::newSolution(mech_path, "gas");
    auto bulk_sol = Cantera::newSolution(mech_path, "carbon_bulk");
    auto surf_sol = Cantera::newSolution(mech_path, "surface", "none", {gas_sol, bulk_sol});
    auto gas = gas_sol->thermo();
    auto surf = std::dynamic_pointer_cast<Cantera::SurfPhase>(surf_sol->thermo());

    gas->setState_TPX(temperature_k, pressure_pa, "CH4:0.95, AR:0.05");
    bulk_sol->thermo()->setState_TP(temperature_k, pressure_pa);
    surf->setState_TP(temperature_k, pressure_pa);

    const uint32_t stages = std::max<uint32_t>(n_stages, 1);
    const double dt_stage = std::max(residence_time_s, 0.0) / static_cast<double>(stages);
    const double area_per_vol = std::max(effective_area_per_vol, 0.0);
    for (uint32_t s = 0; s < stages; ++s) {
        auto reactor = std::make_shared<Cantera::IdealGasConstPressureReactor>(gas_sol, false);
        reactor->setEnergy(false);
        reactor->setInitialVolume(1.0);

        std::vector<std::shared_ptr<Cantera::ReactorBase>> reactors = {reactor};
        auto rsurf = std::make_shared<Cantera::ReactorSurface>(surf_sol, reactors, false);
        rsurf->setArea(area_per_vol);

        Cantera::ReactorNet sim(reactor);
        sim.advance(dt_stage);
    }

    const size_t i_ch4 = gas->speciesIndex("CH4");
    const size_t i_h2 = gas->speciesIndex("H2");
    const size_t i_ar = gas->speciesIndex("AR");
    const size_t i_c2h4 = gas->speciesIndex("C2H4");

    const double x_ch4 = gas->moleFraction(i_ch4);
    const double x_h2 = gas->moleFraction(i_h2);
    const double x_ar = gas->moleFraction(i_ar);
    const double x_c2h4 = (i_c2h4 != Cantera::npos) ? gas->moleFraction(i_c2h4) : 0.0;

    if (x_ar <= 1e-15 || !std::isfinite(x_ar) || !std::isfinite(x_ch4)) {
        return CanteraPfrOutput{0.0, 0.0, 0.0, x_ch4, x_h2, x_c2h4};
    }
    const double n_tot_ratio = 0.05 / x_ar;
    const double dn_ch4 = 0.95 - x_ch4 * n_tot_ratio;
    const double conv = std::clamp(dn_ch4 / 0.95, 0.0, 1.0);
    double h2_sel = 1.0;
    double c_sel = 1.0;
    if (dn_ch4 > 1e-12) {
        const double n_h2 = x_h2 * n_tot_ratio;
        const double n_c2h4 = x_c2h4 * n_tot_ratio;
        h2_sel = std::clamp(n_h2 / (2.0 * dn_ch4), 0.0, 1.0);
        c_sel = std::clamp((dn_ch4 - 2.0 * n_c2h4) / dn_ch4, 0.0, 1.0);
    }
    return CanteraPfrOutput{conv, h2_sel, c_sel, x_ch4, x_h2, x_c2h4};
}

}  // namespace

CanteraPfrOutput run_pfr_isothermal(
    const std::string& mech_path,
    double temperature_k,
    double pressure_pa,
    double residence_time_s,
    double surface_area_vol_ratio,
    uint32_t n_stages) {
    return run_staged_surface_reactors(
        mech_path, temperature_k, pressure_pa, residence_time_s, surface_area_vol_ratio, n_stages);
}

CanteraPfrOutput run_pbr_isothermal(
    const std::string& mech_path,
    double temperature_k,
    double pressure_pa,
    double residence_time_s,
    double catalyst_area_per_vol,
    double effectiveness_factor,
    uint32_t n_stages) {
    return run_staged_surface_reactors(
        mech_path,
        temperature_k,
        pressure_pa,
        residence_time_s,
        catalyst_area_per_vol * std::clamp(effectiveness_factor, 0.01, 1.0),
        n_stages);
}

CanteraPfrOutput run_fluidized_bed(
    const std::string& mech_path,
    double temperature_k,
    double pressure_pa,
    double residence_time_s,
    double surface_area_vol_ratio,
    double bubble_bypass_fraction,
    uint32_t n_stages) {
    auto emul = run_staged_surface_reactors(
        mech_path, temperature_k, pressure_pa, residence_time_s, surface_area_vol_ratio, n_stages);
    const double bypass = std::clamp(bubble_bypass_fraction, 0.0, 0.95);
    const double emul_frac = 1.0 - bypass;
    // Account for constant-pressure molar expansion in the reacted emulsion stream (CH4 -> C(s) + 2 H2).
    const double n_emul = emul_frac * (1.0 + 0.95 * emul.ch4_conversion);
    const double n_byp = bypass;
    const double n_mix = std::max(n_emul + n_byp, 1e-12);
    emul.ch4_conversion *= emul_frac;
    emul.exit_x_h2 = (n_emul * emul.exit_x_h2) / n_mix;
    emul.exit_x_c2h4 = (n_emul * emul.exit_x_c2h4) / n_mix;
    emul.exit_x_ch4 = (n_byp * 0.95 + n_emul * emul.exit_x_ch4) / n_mix;
    return emul;
}

CanteraPfrOutput run_mmbcr(
    const std::string& mech_path,
    double temperature_k,
    double pressure_pa,
    double residence_time_s,
    double interfacial_area_per_vol,
    uint32_t n_cstrs) {
    return run_staged_surface_reactors(
        mech_path, temperature_k, pressure_pa, residence_time_s, interfacial_area_per_vol, n_cstrs);
}

}  // namespace hydrogen::cantera_bridge
