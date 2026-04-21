using Test, MathKit

@testset "Finite Difference" begin

    # =========================================================================
    # A. 多项式精确性测试（最核心的验证）
    #    8阶格式使用9点模板，对 ≤ 8次多项式的导数应当精确
    # =========================================================================

    @testset "fd8_d1! 多项式精确性 (degree 0~8)" begin
        N = 20
        h = 0.1
        x = collect(range(0.0, step=h, length=N))
        df = zeros(N)

        for deg in 0:8
            f = x .^ deg
            fd8_d1!(df, f, h)
            if deg == 0
                exact = zeros(N)
            else
                exact = deg .* x .^ (deg - 1)
            end
            @test df ≈ exact atol=1e-8 rtol=0
        end
    end

    @testset "fd8_d2! 多项式精确性 (degree 0~8)" begin
        N = 20
        h = 0.1
        x = collect(range(0.0, step=h, length=N))
        df = zeros(N)

        for deg in 0:8
            f = x .^ deg
            fd8_d2!(df, f, h)
            if deg <= 1
                exact = zeros(N)
            else
                exact = deg * (deg - 1) .* x .^ (deg - 2)
            end
            @test df ≈ exact atol=1e-6 rtol=0
        end
    end

    # =========================================================================
    # B. 收敛阶测试
    #    对光滑非多项式函数，误差应以 O(h^8) 的速率衰减
    #    加密网格2倍时，误差比应接近 2^8 = 256
    # =========================================================================

    @testset "fd8_d1! 收敛阶 ≈ 8 (sin)" begin
        L = 2π
        N1 = 32;
        N2 = 64
        h1 = L / (N1 - 1)
        h2 = L / (N2 - 1)
        x1 = collect(range(0.0, stop=L, length=N1))
        x2 = collect(range(0.0, stop=L, length=N2))
        df1 = zeros(N1);
        df2 = zeros(N2)
        fd8_d1!(df1, sin.(x1), h1)
        fd8_d1!(df2, sin.(x2), h2)
        skip = 5
        err1 = maximum(abs.(df1[skip:(N1 - skip + 1)] .- cos.(x1[skip:(N1 - skip + 1)])))
        err2 = maximum(abs.(df2[skip:(N2 - skip + 1)] .- cos.(x2[skip:(N2 - skip + 1)])))
        order = log2(err1 / err2)
        @test order > 7.5
    end

    @testset "fd8_d2! 收敛阶 ≈ 8 (sin)" begin
        L = 2π
        N1 = 32;
        N2 = 64
        h1 = L / (N1 - 1)
        h2 = L / (N2 - 1)
        x1 = collect(range(0.0, stop=L, length=N1))
        x2 = collect(range(0.0, stop=L, length=N2))
        df1 = zeros(N1);
        df2 = zeros(N2)
        fd8_d2!(df1, sin.(x1), h1)
        fd8_d2!(df2, sin.(x2), h2)
        skip = 5
        err1 = maximum(abs.(df1[skip:(N1 - skip + 1)] .- (-sin.(x1[skip:(N1 - skip + 1)]))))
        err2 = maximum(abs.(df2[skip:(N2 - skip + 1)] .- (-sin.(x2[skip:(N2 - skip + 1)]))))
        order = log2(err1 / err2)
        @test order > 7.5
    end

    # =========================================================================
    # C. 具体解析函数测试
    #    用 exp, sin, cos, 高次多项式 验证数值导数与解析导数的接近程度
    # =========================================================================

    @testset "fd8_d1! exp(x)" begin
        N = 200
        h = 0.01
        x = collect(range(0.0, step=h, length=N))
        f = exp.(x)
        df = zeros(N)
        fd8_d1!(df, f, h)
        exact = exp.(x)
        @test maximum(abs.(df .- exact)) < 1e-12
    end

    @testset "fd8_d2! exp(x)" begin
        N = 200
        h = 0.01
        x = collect(range(0.0, step=h, length=N))
        f = exp.(x)
        df = zeros(N)
        fd8_d2!(df, f, h)
        exact = exp.(x)
        @test maximum(abs.(df .- exact)) < 2e-10
    end

    @testset "fd8_d1! cos(x)" begin
        N = 200
        h = 0.01
        x = collect(range(0.0, step=h, length=N))
        f = cos.(x)
        df = zeros(N)
        fd8_d1!(df, f, h)
        exact = -sin.(x)
        @test maximum(abs.(df .- exact)) < 1e-12
    end

    @testset "fd8_d2! cos(x)" begin
        N = 200
        h = 0.01
        x = collect(range(0.0, step=h, length=N))
        f = cos.(x)
        df = zeros(N)
        fd8_d2!(df, f, h)
        exact = -cos.(x)
        @test maximum(abs.(df .- exact)) < 2e-10
    end

    # =========================================================================
    # D. 边界模板单独测试
    #    分别检查前4个点和后4个点的精度
    # =========================================================================

    @testset "fd8_d1! 边界点精度" begin
        N = 100
        h = 0.05
        x = collect(range(1.0, step=h, length=N))
        f = exp.(x)
        df = zeros(N)
        fd8_d1!(df, f, h)
        exact = exp.(x)
        for i in [1, 2, 3, 4, N-3, N-2, N-1, N]
            @test abs(df[i] - exact[i]) < 2e-9
        end
    end

    @testset "fd8_d2! 边界点精度" begin
        N = 100
        h = 0.05
        x = collect(range(1.0, step=h, length=N))
        f = exp.(x)
        df = zeros(N)
        fd8_d2!(df, f, h)
        exact = exp.(x)
        for i in [1, 2, 3, 4, N-3, N-2, N-1, N]
            @test abs(df[i] - exact[i]) < 2e-7
        end
    end

    # =========================================================================
    # E. 最小网格测试 (N=9)
    #    9点模板的极端情况：内部循环只有1个点
    # =========================================================================

    @testset "fd8_d1! 最小网格 N=9" begin
        N = 9
        h = 0.5
        x = collect(range(0.0, step=h, length=N))
        for deg in 0:8
            f = x .^ deg
            df = zeros(N)
            fd8_d1!(df, f, h)
            exact = deg == 0 ? zeros(N) : deg .* x .^ (deg - 1)
            @test df ≈ exact atol=1e-7 rtol=0
        end
    end

    @testset "fd8_d2! 最小网格 N=9" begin
        N = 9
        h = 0.5
        x = collect(range(0.0, step=h, length=N))
        for deg in 0:8
            f = x .^ deg
            df = zeros(N)
            fd8_d2!(df, f, h)
            exact = deg <= 1 ? zeros(N) : deg * (deg - 1) .* x .^ (deg - 2)
            @test df ≈ exact atol=1e-5 rtol=0
        end
    end

    # =========================================================================
    # F. 不同步长 h 测试
    #    确保算法对各种 h 值都正确工作
    # =========================================================================

    @testset "fd8_d1! 不同步长" begin
        N = 30
        for h in [0.001, 0.01, 0.1, 0.5, 1.0]
            x = collect(range(0.0, step=h, length=N))
            f = x .^ 5
            df = zeros(N)
            fd8_d1!(df, f, h)
            exact = 5.0 .* x .^ 4
            @test df ≈ exact atol=1e-6 rtol=0
        end
    end

    @testset "fd8_d2! 不同步长" begin
        N = 30
        for h in [0.001, 0.01, 0.1, 0.5, 1.0]
            x = collect(range(0.0, step=h, length=N))
            f = x .^ 5
            df = zeros(N)
            fd8_d2!(df, f, h)
            exact = 20.0 .* x .^ 3
            @test df ≈ exact atol=1e-4 rtol=0
        end
    end

    # =========================================================================
    # G. in-place 行为测试
    #    确认函数正确地写入 df 并返回 df
    # =========================================================================

    @testset "fd8_d1! 返回值是 df 本身" begin
        N = 20
        h = 0.1
        x = collect(range(0.0, step=h, length=N))
        f = sin.(x)
        df = zeros(N)
        ret = fd8_d1!(df, f, h)
        @test ret === df
    end

    @testset "fd8_d2! 返回值是 df 本身" begin
        N = 20
        h = 0.1
        x = collect(range(0.0, step=h, length=N))
        f = sin.(x)
        df = zeros(N)
        ret = fd8_d2!(df, f, h)
        @test ret === df
    end

    # =========================================================================
    # H. 边界模板反对称/对称验证
    #    d=1: 右边界系数 = 左边界系数逆序取负
    #    d=2: 右边界系数 = 左边界系数逆序
    # =========================================================================

    @testset "fd8_d1! 左右边界反对称" begin
        N = 20
        h = 0.1
        x = collect(range(0.0, step=h, length=N))
        df_fwd = zeros(N)
        df_bwd = zeros(N)

        for deg in 0:8
            f_fwd = x .^ deg
            fd8_d1!(df_fwd, f_fwd, h)

            x_rev = reverse(x)
            f_bwd = x_rev .^ deg
            fd8_d2!(df_bwd, f_bwd, h)  # placeholder, we test via symmetry below
        end

        e = zeros(9)
        e_rev = zeros(9)
        h_test = 1.0
        x9 = collect(range(0.0, step=h_test, length=9))

        for basis_idx in 1:9
            f_test = zeros(9)
            f_test[basis_idx] = 1.0
            df_test = zeros(9)
            fd8_d1!(df_test, f_test, h_test)
            e[basis_idx] = df_test[1]
            e_rev[basis_idx] = df_test[9]
        end
        @test e ≈ -reverse(e_rev) atol=1e-14
    end

    @testset "fd8_d2! 左右边界对称" begin
        h_test = 1.0
        e = zeros(9)
        e_rev = zeros(9)

        for basis_idx in 1:9
            f_test = zeros(9)
            f_test[basis_idx] = 1.0
            df_test = zeros(9)
            fd8_d2!(df_test, f_test, h_test)
            e[basis_idx] = df_test[1]
            e_rev[basis_idx] = df_test[9]
        end
        @test e ≈ reverse(e_rev) atol=1e-14
    end

    # =========================================================================
    # I. 内部模板系数验证
    #    直接提取内部模板系数，与已知标准值比较
    # =========================================================================

    @testset "fd8_d1! 内部模板系数" begin
        N = 20
        h = 1.0
        mid = 10
        known_d1 = [1//280, -4//105, 1//5, -4//5, 0, 4//5, -1//5, 4//105, -1//280]

        for (k, offset) in enumerate(-4:4)
            f = zeros(N)
            f[mid + offset] = 1.0
            df = zeros(N)
            fd8_d1!(df, f, h)
            @test abs(df[mid] - Float64(known_d1[k])) < 1e-15
        end
    end

    @testset "fd8_d2! 内部模板系数" begin
        N = 20
        h = 1.0
        mid = 10
        known_d2 = [-1//560, 8//315, -1//5, 8//5, -205//72, 8//5, -1//5, 8//315, -1//560]

        for (k, offset) in enumerate(-4:4)
            f = zeros(N)
            f[mid + offset] = 1.0
            df = zeros(N)
            fd8_d2!(df, f, h)
            @test abs(df[mid] - Float64(known_d2[k])) < 1e-15
        end
    end

    # =========================================================================
    # J. 高次多项式（degree=9）非精确性验证
    #    8阶格式不应精确求解9次多项式的导数，误差应可测量
    # =========================================================================

    @testset "fd8_d1! degree 9 有截断误差" begin
        N = 50
        h = 0.1
        x = collect(range(0.0, step=h, length=N))
        f = x .^ 9
        df = zeros(N)
        fd8_d1!(df, f, h)
        exact = 9.0 .* x .^ 8
        @test maximum(abs.(df .- exact)) > 1e-10
    end

    @testset "fd8_d2! degree 9 有截断误差" begin
        N = 50
        h = 0.1
        x = collect(range(0.0, step=h, length=N))
        f = x .^ 9
        df = zeros(N)
        fd8_d2!(df, f, h)
        exact = 72.0 .* x .^ 7
        @test maximum(abs.(df .- exact)) > 1e-10
    end

    # =========================================================================
    # K. 不同起始点测试
    #    确保函数在非零起点的网格上也正确工作
    # =========================================================================

    @testset "fd8_d1! 非零起点" begin
        N = 50
        h = 0.05
        x = collect(range(5.0, step=h, length=N))
        f = sin.(x)
        df = zeros(N)
        fd8_d1!(df, f, h)
        exact = cos.(x)
        @test maximum(abs.(df .- exact)) < 1e-11
    end

    @testset "fd8_d2! 非零起点" begin
        N = 50
        h = 0.05
        x = collect(range(5.0, step=h, length=N))
        f = sin.(x)
        df = zeros(N)
        fd8_d2!(df, f, h)
        exact = -sin.(x)
        @test maximum(abs.(df .- exact)) < 1e-9
    end
end
