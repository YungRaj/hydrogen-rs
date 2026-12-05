#include "pipeline/reactors/cantera_bridge.hpp"

#include <cantera/zerodim.h>
#include <cantera/base/Solution.h>
#include <cantera/thermo/SurfPhase.h>
#include <cantera/kinetics/InterfaceKinetics.h>

#include <algorithm>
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

    const double dt_stage = residence_time_s / std::max<uint32_t>(n_stages, 1);
    for (uint32_t s = 0; s < n_stages; ++s) {
        auto reactor = std::make_shared<Cantera::IdealGasConstPressureReactor>(gas_sol, false);
        reactor->setEnergy(false);

        std::vector<std::shared_ptr<Cantera::ReactorBase>> reactors = {reactor};
        auto rsurf = std::make_shared<Cantera::ReactorSurface>(surf_sol, reactors, false);
        rsurf->setArea(effective_area_per_vol);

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

    const double conv = std::clamp(1.0 - (x_ch4 / x_ar) / (0.95 / 0.05), 0.0, 1.0);
    return CanteraPfrOutput{conv, 1.0, 1.0, x_ch4, x_h2, x_c2h4};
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
    emul.ch4_conversion *= emul_frac;
    emul.exit_x_h2 *= emul_frac;
    emul.exit_x_c2h4 *= emul_frac;
    emul.exit_x_ch4 = bypass * 0.95 + emul_frac * emul.exit_x_ch4;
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
