# Single-cell time-lapse (SCTL) part of the extrinsic apoptosis model as a NoLimits model.
# Fixed effects on the natural scale in the order of log_xi (beta in R^24, then the variances D in R^11). All are
# declared with scale = :log, so the optimizer works in log_xi except entry 22, where it works in log alpha (log_xi has
# logit(alpha / lin_alpha_max) there; see to_optimizer_parameters).
# Random effects carry their location: log_x_i ~ N(log x, D). alpha_i = lin_alpha_max logistic(logit_alpha_i).
# c = 1 for CD95-HeLa, 0 for wild type, selects the location and variance of R0, PrER0 and PrNES0.
# Error SDs: sigma_bar per observable, without division by sqrt(n) (1e-3, 5e-3, 3, 5, 300), death time 5 min.
# The model is built at run time by a function. NoLimits keeps the generated functions of a model in its own
# cache, which a model constant from the precompiled package would not restore.
apoptosis_model() = @Model begin
    @fixedEffects begin
        KDR = RealNumber(1.0; scale = :log); KDL = RealNumber(1.0; scale = :log); kF = RealNumber(1.0; scale = :log)
        koF = RealNumber(1.0; scale = :log); k55 = RealNumber(1.0; scale = :log); kcis = RealNumber(1.0; scale = :log)
        ktr55 = RealNumber(1.0; scale = :log); ktr43 = RealNumber(1.0; scale = :log)
        kin = RealNumber(1.0; scale = :log); kbid = RealNumber(1.0; scale = :log); kpr = RealNumber(1.0; scale = :log)
        R0_CD95 = RealNumber(1.0; scale = :log); R0_wt = RealNumber(1.0; scale = :log)
        FADD0 = RealNumber(1.0; scale = :log); p55_0 = RealNumber(1.0; scale = :log)
        BID0 = RealNumber(1.0; scale = :log); PrER0_CD95 = RealNumber(1.0; scale = :log)
        PrER0_wt = RealNumber(1.0; scale = :log); PrNES0_CD95 = RealNumber(1.0; scale = :log)
        PrNES0_wt = RealNumber(1.0; scale = :log); V = RealNumber(1.0; scale = :log)
        alpha = RealNumber(0.5; scale = :log); sG = RealNumber(1.0; scale = :log); sC = RealNumber(1.0; scale = :log)
        D_1 = RealNumber(1.0; scale = :log); D_2 = RealNumber(1.0; scale = :log); D_3 = RealNumber(1.0; scale = :log)
        D_4 = RealNumber(1.0; scale = :log); D_5 = RealNumber(1.0; scale = :log); D_6 = RealNumber(1.0; scale = :log)
        D_7 = RealNumber(1.0; scale = :log); D_8 = RealNumber(1.0; scale = :log); D_9 = RealNumber(1.0; scale = :log)
        D_10 = RealNumber(1.0; scale = :log); D_11 = RealNumber(1.0; scale = :log)
    end
    @covariates begin
        t = Covariate()
        L = ConstantCovariate(; constant_on = :ID)     # CD95L dose (nM)
        c = ConstantCovariate(; constant_on = :ID)     # 1 = CD95-HeLa, 0 = wild type
    end
    @randomEffects begin
        log_R0_i = RandomEffect(Normal(c * log(R0_CD95) + (1 - c) * log(R0_wt), sqrt(c * D_1 + (1 - c) * D_2));
                                column = :ID)
        log_FADD0_i = RandomEffect(Normal(log(FADD0), sqrt(D_3)); column = :ID)
        log_p55_0_i = RandomEffect(Normal(log(p55_0), sqrt(D_4)); column = :ID)
        log_BID0_i = RandomEffect(Normal(log(BID0), sqrt(D_5)); column = :ID)
        log_PrER0_i = RandomEffect(Normal(c * log(PrER0_CD95) + (1 - c) * log(PrER0_wt),
                                          sqrt(c * D_6 + (1 - c) * D_7)); column = :ID)
        log_PrNES0_i = RandomEffect(Normal(c * log(PrNES0_CD95) + (1 - c) * log(PrNES0_wt),
                                           sqrt(c * D_8 + (1 - c) * D_9)); column = :ID)
        log_V_i = RandomEffect(Normal(log(V), sqrt(D_10)); column = :ID)
        logit_alpha_i = RandomEffect(Normal(log(alpha / (1 - 1e-6 - alpha)), sqrt(D_11)); column = :ID)
    end
    @preDifferentialEquation begin
        R0_i = exp(log_R0_i); FADD0_i = exp(log_FADD0_i); p55_0_i = exp(log_p55_0_i); BID0_i = exp(log_BID0_i)
        PrER0_i = exp(log_PrER0_i); PrNES0_i = exp(log_PrNES0_i); V_i = exp(log_V_i)
        alpha_i = (1 - 1e-6) / (1 + exp(-logit_alpha_i))
        thr = alpha_i * BID0_i                          # death threshold on tBID
        C0 = KDL^2 * L * R0_i^3 / ((L + KDL) * (KDL^2 * R0_i^2 + KDR * (L + KDL)^2))   # C* in equilibrium at t = 0
    end
    @DifferentialEquation begin
        D(C)       ~ 0.0
        D(FADD)    ~ -(kF * C * FADD - koF * DISC)
        D(DISC)    ~ (kF * C * FADD - koF * DISC) - k55 * DISC * p55 + kcis * p43 + (ktr55 * (DISCp55 + p30) + ktr43 * p43) * p30
        D(p55)     ~ -k55 * DISC * p55
        D(DISCp55) ~ k55 * DISC * p55 - kcis * DISCp55 - (ktr55 * (DISCp55 + p30) + ktr43 * p43) * DISCp55
        D(p30)     ~ kcis * DISCp55 - (ktr55 * (DISCp55 + p30) + ktr43 * p43) * p30
        D(p43)     ~ (ktr55 * (DISCp55 + p30) + ktr43 * p43) * DISCp55 - kcis * p43
        D(p18)     ~ kcis * p43 + (ktr55 * (DISCp55 + p30) + ktr43 * p43) * p30 - kin * p18
        D(p18i)    ~ kin * p18
        D(BID)     ~ -kbid * (p43 + p18) * BID
        D(tBID)    ~ kbid * (p43 + p18) * BID
        D(PrF_ER)  ~ -kpr * p18 * PrF_ER
        D(Pr_ER)   ~ kpr * p18 * PrF_ER
        D(PrF_NES) ~ -kpr * (p43 + p18) * PrF_NES
        D(Pr_NES)  ~ kpr * (p43 + p18) * PrF_NES
    end
    @initialDE begin
        C = C0; FADD = FADD0_i; DISC = 0.0; p55 = p55_0_i; DISCp55 = 0.0; p30 = 0.0; p43 = 0.0; p18 = 0.0
        p18i = 0.0; BID = BID0_i; tBID = 0.0; PrF_ER = PrER0_i; Pr_ER = 0.0; PrF_NES = PrNES0_i; Pr_NES = 0.0
    end
    @formulas begin
        tc = crossing_time(:tBID, :thr)        # death time, t_end of the cell if no crossing
        rv = crossing_rootval(:tBID, :thr)     # 0 if crossed, else tBID(t_end) - alpha_i BID0_i
        yp18 ~ Normal(kpr * p18(t), 1e-3)
        yp43 ~ Normal(kpr * p43(t), 5e-3)
        yER  ~ Normal(sG * PrF_ER(t), 3.0)
        yNES ~ Normal(sC * PrF_NES(t), 5.0)
        yV   ~ Normal(V_i, 300.0)
        z    ~ Normal(tc, 5.0)
        rz   ~ Normal(rv, 5.0)
    end
end
