using PlotlyJS, CSV
# using CairoMakie
# using Makie
using Ferrite,CUDA, Test
using ForwardDiff
using Roots
using RootSolvers
#using Plots
using FerriteGmsh
using BenchmarkTools
using IntervalArithmetic, IntervalRootFinding
#using BenchmarkPlots, StatsPlots
using DataFrames

# create a grid 
grid = generate_grid(Tetrahedron, (2, 2, 2));
dh = DofHandler(grid)
add!(dh, :u, Lagrange{RefTetrahedron, 1}()^3)
#push!(dh, :u, 3, Lagrange{3, RefTetrahedron,1}())
a = Ferrite.__close!(dh)
# u = Array{Float64,1}(undef,1000)
# #a = Ferrite.__close!(dh)
# vtk_grid("my-solutionn", dh) do vtk
#     vtk_point_data(vtk, dh, u)
# end

#Node
struct Node_
    x
    y
    z
end

#Edge
mutable struct Edge
    nodes::NTuple{2,Node_}
end
#Umloegende Edge-Winkel der jeweiligen Knoten 
mutable struct Angles
    vertex::Int64
    angles::NTuple{3,Float64}
end
#Tetrahedron
struct Tetrahedron_
    nodes::NTuple{4,Int64}
    edges::NTuple{6,Edge}
    anglesPerVertex::NTuple{4,Angles}
end


#calculate Angle
function angle(a, b)
    if(a.nodes[1] != b.nodes[1] && a.nodes[2] != b.nodes[2])
        posX1 = (a.nodes[1].x - a.nodes[2].x)
        posY1 = (a.nodes[1].y - a.nodes[2].y)
        posZ1 = (a.nodes[1].z - a.nodes[2].z)
        vec1 = [posX1, posY1, posZ1]
        posX2 = (b.nodes[2].x - b.nodes[1].x)
        posY2 = (b.nodes[2].y - b.nodes[1].y)
        posZ2 = (b.nodes[2].z - b.nodes[1].z)
        vec2 = [posX2, posY2, posZ2]
    else 
        posX1 = (a.nodes[2].x - a.nodes[1].x)
        posY1 = (a.nodes[2].y - a.nodes[1].y)
        posZ1 = (a.nodes[2].z - a.nodes[1].z)
        vec1 = [posX1, posY1, posZ1]
        posX2 = (b.nodes[2].x - b.nodes[1].x)
        posY2 = (b.nodes[2].y - b.nodes[1].y)
        posZ2 = (b.nodes[2].z - b.nodes[1].z)
        vec2 = [posX2, posY2, posZ2]
    end
   
    
    return acosd(clamp(vec1⋅vec2/(norm(vec1)*norm(vec2)), -1, 1)) 
end


#get Tetrahedra Information
function Tetrahedron_(i::Int)
    kells = Array{Tuple{Node{3,Float64},Node{3,Float64}}, 1}() 
    d = Dict{Int, Array{Edge}}()
    
    #edges = [Set{Tuple{Node{2,Float64},Node{2,Float64}}}() for k=1:1, j=1:4]
    
        anglesPerVertex = Array{Angles, 1}()
        edg = Array{Edge,1}()
        nod = Array{Int,1}()
      
        for k in 1:3
    
            e = grid.cells[i].nodes[k]
        
            for s in 1:4-k
                c = k+s
                if(c >= 5) 
                    c = c%4
                end
                e1 = grid.cells[i].nodes[c]
                nodesidcx = getnodes(grid, e);
                nodesidcx1 = getnodes(grid,e1);
                t1 = Node_(nodesidcx.x[1], nodesidcx.x[2], nodesidcx.x[3])
                t2 = Node_(nodesidcx1.x[1], nodesidcx1.x[2], nodesidcx1.x[3])
                nd = Edge((t1,t2))
                push!(edg, nd)
                
            end
            push!(nod,e)
            
        
        end
        push!(nod, grid.cells[i].nodes[4])
        for v in 1:4
            node = getnodes(grid, nod[v])
            ang = Array{Float64,1}()
            active_edg = Array{Edge,1}()
            for e in 1:6
                if(Node_(node.x[1],node.x[2],node.x[3]) in edg[e].nodes)
                    push!(active_edg, edg[e])
                end
            end 
            a1 = angle(active_edg[2],active_edg[1])
            a2 = angle(active_edg[3],active_edg[1])
            a3 = angle(active_edg[2],active_edg[3])
            angles = Angles(nod[v],(a1,a2,a3))
            push!(anglesPerVertex,angles)
        end 
    
        #alle drei Winkeln an den Knoten anschauen zwischen den Edges 
        #edg[1] geht von 1 nach 2
        #edge[2] geht von 2 nach 3
        #edg[3] geht von 1 nach 3
        #angle(1,3) ist v1 
        #angle(1,2) ist v2 
        #angle(2,3) ist v3 
        return Tetrahedron_((nod[1],nod[2],nod[3],nod[4]),(edg[1],edg[2],edg[3],edg[4],edg[5],edg[6]),(anglesPerVertex[1], anglesPerVertex[2], anglesPerVertex[3], anglesPerVertex[4]))
        #push!(d, i => edg)
        #show(edg)
    
end
 
#all vertices
allVertices = getnodes(grid)
#seed vertices
seedVertices = [1]
#active list 
activeList = Array{Int,1}()

#input: nodes
function calculateEdgeLength(a,b)
    calculatedVector = (b.x - a.x)
    #length = sqrt( (calculatedVector[1])^2 + (calculatedVector[2])^2 + (calculatedVector[3])^2)
    return calculatedVector
end

#speed function
#f(x) = x/2
f = 1

#hier werden zu den Vertices alle benachbarten Vertices zugeordnet
function create_unique_one_ring3D() 
    d = Dict{Int, Array{Int,1}}()
    a1 = enumerate(getcells(grid))
    #maxnodescount
    #mNC = size(getnodes(grid))[1]

    #vertices connected to vi by an edge
    for(i,cell) in a1
        z1 = Tetrahedron_(i).nodes 
        j = 0
        for x in z1
            j += 1
            oN = filter(!=(x), z1)
            oj = [i for i in oN]
            try
                push!(d, z1[j] => unique(vcat(d[z1[j]],oj)))
            catch
                push!(d, z1[j] => unique(oj))
            end  
        end
    end
    return d
end
#hier werden zu den Vertices alle triangles mit den vertices zugeordnet 
function create_one_ring3D() 
    d = Dict{Int, Array{Int,1}}()
    a1 = enumerate(getcells(grid))
    #maxnodescount
    #mNC = size(getnodes(grid))[1]

    #vertices connected to vi by an edge
    for(i,cell) in a1
        z1 = Tetrahedron_(i).nodes 
        j = 0
        for x in z1
            j += 1
            oj = [i for i in z1]
            try
                push!(d, x => vcat(d[x],oj))
            catch
                push!(d, x => oj)
            end
        end
        # for x in z1
        #     j += 1
        #     oN = filter(!=(x), z1)
        #     oj = [i for i in oN]
        #     try
        #         push!(d, z1[j] => unique(vcat(d[z1[j]],oj)))
        #     catch
        #         push!(d, z1[j] => unique(oj))
        #     end  
        # end
    end
    return d
end
unique_oneRing = create_unique_one_ring3D()
oneRing = create_one_ring3D()
#(x1-lambda*x2)^2 + (y1-lambda*y2)^2 + (z1-lambda*z2)^2

gh(lambda,w1,w2,phi_k,Φᵢ,M) = (lambda*abs(Φᵢ-phi_k))+phi_k+(sqrt((permutedims(-lambda*w1 + w2) * M * (-lambda*w1 + w2))[1]))
gh1(lambda₁,lambda₂,phi_j,phi_k,Φₚ,_M) = lambda₁*phi_j + lambda₂*phi_k + (1-lambda₁-lambda₂)*Φₚ + sqrt(([lambda₁ lambda₂ 1] * _M * [lambda₁; lambda₂; 1])[1])
# M = [1 0 0;
#     0 1 0;
#     0 0 1]
M = [1 0 0; 0 1 0; 0 0 1]
#local solver to check the three faces 
#local solver for structured 2d triangle mesh, für 3d kommt noch die z-achse hinzu im solver  
function localSolver2D_2(phi_k, phi_j, e1, e2, f)
    timeValues1 = Array{Float64,1}()
    x_1 = e1[1]
    y_1 = e1[2]
    z_1 = e1[3]
    x_2 = e2[1]
    y_2 = e2[2]
    z_2 = e2[3]
    # x_1 = 1
    # x_2 = 1
    # y_1 = 2
    # y_2 = 2
    # z_1 = 1
    # z_2 = 1
    # phi_k = 2
    # phi_j = 1
    t = phi_k - phi_j
    if ((-2*x_1*x_2*abs(t)^2 - 2*y_1*y_2*abs(t)^2 - 2*z_1*z_2*abs(t)^2 + 2*f^2 * x_2^2 * y_1 * y_2 + 2 * f^2 * x_1 * x_2 * y_2^2 + 2 * f^2 * x_2^2 * z_1 * z_2 + 2 * f^2 * x_1 * x_2 * z_2^2 + 2 * f^2 * x_1 * x_2^3 + 2*f^2 * y_1 * y_2 * z_2^2 + 2 * f^2 * y_2^2 * z_1 * z_2 + 2*f^2 * y_1 * y_2^3 + 2 * f^2 * z_1 * z_2^3)^2 - 4*(x_1^2 * abs(t)^2 + y_1^2 * abs(t)^2 + z_1^2 * abs(t)^2 - 2 * f^2 * x_1 * x_2 * y_1 * y_2 - 2 * f^2 * x_1 * x_2 * z_1 * z_2 + f^2 * (-x_1^2) * x_2^2 - 2 * f^2 * y_1 * y_2 * z_1 * z_2 - f^2 * y_1^2 * y_2^2 - f^2 * z_1^2 * z_2^2) * (x_2^2 * abs(t)^2 + y_2^2 * abs(t)^2 + z_2^2 * abs(t)^2 - 2*f^2 * x_2^2 * y_2^2 - 2 * f^2*x_2^2 * z_2^2 - f^2 * x_2^4 - 2 * f^2 * y_2^2 * z_2^2 - f^2 * y_2^4 - f^2 * z_2^4) < 0.0)
        r1 = -1.0
        r2 = -1.0 
    else
        r1 = (-sqrt((-2*x_1*x_2*abs(t)^2 - 2*y_1*y_2*abs(t)^2 - 2*z_1*z_2*abs(t)^2 + 2*f^2 * x_2^2 * y_1 * y_2 + 2 * f^2 * x_1 * x_2 * y_2^2 + 2 * f^2 * x_2^2 * z_1 * z_2 + 2 * f^2 * x_1 * x_2 * z_2^2 + 2 * f^2 * x_1 * x_2^3 + 2*f^2 * y_1 * y_2 * z_2^2 + 2 * f^2 * y_2^2 * z_1 * z_2 + 2*f^2 * y_1 * y_2^3 + 2 * f^2 * z_1 * z_2^3)^2 - 4*(x_1^2 * abs(t)^2 + y_1^2 * abs(t)^2 + z_1^2 * abs(t)^2 - 2 * f^2 * x_1 * x_2 * y_1 * y_2 - 2 * f^2 * x_1 * x_2 * z_1 * z_2 + f^2 * (-x_1^2) * x_2^2 - 2 * f^2 * y_1 * y_2 * z_1 * z_2 - f^2 * y_1^2 * y_2^2 - f^2 * z_1^2 * z_2^2) * (x_2^2 * abs(t)^2 + y_2^2 * abs(t)^2 + z_2^2 * abs(t)^2 - 2*f^2 * x_2^2 * y_2^2 - 2 * f^2*x_2^2 * z_2^2 - f^2 * x_2^4 - 2 * f^2 * y_2^2 * z_2^2 - f^2 * y_2^4 - f^2 * z_2^4)) + 2*x_1*x_2 * abs(t)^2 + 2 * y_1 * y_2 * abs(t)^2 + 2 * z_1 * z_2 * abs(t)^2 - 2 * f^2 * x_2^2 * y_1 * y_2 - 2 * f^2 * x_1 * x_2 * y_2^2 - 2*f^2 * x_2^2 * z_1 * z_2 - 2*f^2 * x_1 * x_2 * z_2^2 - 2*f^2 * x_1 * x_2^3 - 2 * f^2 * y_1 * y_2 * z_2^2 - 2 * f^2 * y_2^2 * z_1 * z_2 - 2 * f^2 * y_1 * y_2^3 - 2 * f^2 * z_1 * z_2^3)/(2 * (x_2^2 * abs(t)^2 + y_2^2 * abs(t)^2 + z_2^2 * abs(t)^2 - 2*f^2 * x_2^2 * y_2^2 - 2*f^2 * x_2^2 * z_2^2 - f^2 * x_2^4 - 2*f^2 * y_2^2 * z_2^2 - f^2 * y_2^4 - f^2 * z_2^4))
        r2 = (sqrt((-2*x_1*x_2*abs(t)^2 - 2*y_1*y_2*abs(t)^2 - 2*z_1*z_2*abs(t)^2 + 2*f^2 * x_2^2 * y_1 * y_2 + 2 * f^2 * x_1 * x_2 * y_2^2 + 2 * f^2 * x_2^2 * z_1 * z_2 + 2 * f^2 * x_1 * x_2 * z_2^2 + 2 * f^2 * x_1 * x_2^3 + 2*f^2 * y_1 * y_2 * z_2^2 + 2 * f^2 * y_2^2 * z_1 * z_2 + 2*f^2 * y_1 * y_2^3 + 2 * f^2 * z_1 * z_2^3)^2 - 4*(x_1^2 * abs(t)^2 + y_1^2 * abs(t)^2 + z_1^2 * abs(t)^2 - 2 * f^2 * x_1 * x_2 * y_1 * y_2 - 2 * f^2 * x_1 * x_2 * z_1 * z_2 + f^2 * (-x_1^2) * x_2^2 - 2 * f^2 * y_1 * y_2 * z_1 * z_2 - f^2 * y_1^2 * y_2^2 - f^2 * z_1^2 * z_2^2) * (x_2^2 * abs(t)^2 + y_2^2 * abs(t)^2 + z_2^2 * abs(t)^2 - 2*f^2 * x_2^2 * y_2^2 - 2 * f^2*x_2^2 * z_2^2 - f^2 * x_2^4 - 2 * f^2 * y_2^2 * z_2^2 - f^2 * y_2^4 - f^2 * z_2^4)) + 2*x_1*x_2 * abs(t)^2 + 2 * y_1 * y_2 * abs(t)^2 + 2 * z_1 * z_2 * abs(t)^2 - 2 * f^2 * x_2^2 * y_1 * y_2 - 2 * f^2 * x_1 * x_2 * y_2^2 - 2*f^2 * x_2^2 * z_1 * z_2 - 2*f^2 * x_1 * x_2 * z_2^2 - 2*f^2 * x_1 * x_2^3 - 2 * f^2 * y_1 * y_2 * z_2^2 - 2 * f^2 * y_2^2 * z_1 * z_2 - 2 * f^2 * y_1 * y_2^3 - 2 * f^2 * z_1 * z_2^3)/(2 * (x_2^2 * abs(t)^2 + y_2^2 * abs(t)^2 + z_2^2 * abs(t)^2 - 2*f^2 * x_2^2 * y_2^2 - 2*f^2 * x_2^2 * z_2^2 - f^2 * x_2^4 - 2*f^2 * y_2^2 * z_2^2 - f^2 * y_2^4 - f^2 * z_2^4))
    end
    
    re1 = gh(r1,x_1,x_2,y_1,y_2,z_1,z_2,phi_k,phi_j,f)
    re2 = gh(r2,x_1,x_2,y_1,y_2,z_1,z_2,phi_k,phi_j,f)

    # z = lambda -> ForwardDiff.derivative(gh, lambda)
    # v = find_zeros(z,0,1)
    push!(timeValues1,gh(0,x_1,x_2,y_1,y_2,z_1,z_2,phi_k,phi_j,f))
    push!(timeValues1,gh(1,x_1,x_2,y_1,y_2,z_1,z_2,phi_k,phi_j,f))
    #v = find_zeros(z,0,1)
    #falls lambda nicht leer ist
    if r1 > 0.0 && r1 < 1.0
        push!(timeValues1,re1) 
    elseif r2 > 0.0 && r2 < 1.0
        push!(timeValues1,re2) 
    end 
    if isempty(timeValues1)
        return 0 
    end
    return min(timeValues1...)
end
# M-Matrix
# a1 b1 c1           M[1,1] M[1,2] M[1,3]
# a2 b2 c2 steht für M[2,1] M[2,2] M[2,3]
# a3 b3 c3           M[3,1] M[3,2] M[3,3]
# x1,y1,z1 stehen für x1_second, usw. 
# x2,y2,z2 stehen für x1_end, usw. 
# das hier steht unter der wurzel
# a1*(lambda^2*x1^2 + x2*(2*lambda*x1 + x2)) + a2*(lambda^2 * x1*y1 + lambda*x1*y2 + x2*(lambda*y1 + y2)) + a3*(lambda^2 * x1 * z1 + lambda*x1*z2 + x2*(lambda*z1 + z2)) + b1*(lambda^2 * x1*y1 + lambda*x1*y2 + x2*(lambda*y1 + y2)) + b2*(y1*(lambda^2 * y1 + 2*lambda*y2) + y2^2) + b3*(z1*(lambda^2 * y1 + lambda * y2) + lambda*y1*z2 + y2*z2) + c1*(lambda^2 * x1 * z1 + lambda * x1*z2 + x2*(lambda * z1 + z2)) + c2*(z1 * (lambda^2 * y1 + lambda*y2) + lambda*y1*z2 + y2*z2) + z1*(c3*lambda^2 * z1 + 2 * c3*lambda*z2) + c3*z2^2

function localSolver2D_3(phi_k, Φᵢ, e1, e2, M)
    timeValues1 = Array{Float64,1}()
    x1_End = e1[1]
    y1_End = e1[2]
    z1_End = e1[3]
    x1_Second = e2[1]
    y1_Second = e2[2]
    z1_Second = e2[3]
    #eΔ = lambda*w1 + w2
    # x1_End = 1
    # y1_End = 1
    # z1_End = 1
    # x1_Second = 2
    # y1_Second = 4
    # z1_Second = 2
    w1 = [x1_Second; y1_Second; z1_Second]
    w2 = [x1_End; y1_End; z1_End]
    # Φᵢ = 2
    # phi_k = 1
    t = (Φᵢ-phi_k)^2
    # k = sqrt(t)
    p₁₂ = (permutedims(w1) * M * w2)[1]
    p₁₁ = (permutedims(w1) * M * w1)[1]
    p₂₂ = (permutedims(w2) * M * w2)[1]
    # The solution of the qudratic problem is 
   

    if ((4*(-p₁₂*t + p₁₁*p₁₂)^2 - 4*(p₁₁*t - (p₁₁)^2)*(p₂₂*t - (p₁₂)^2)) < 0.0)
        r1 = -2.0
        r2 = -2.0 
    else
        r1 = (-(-2*p₁₂*t + 2*p₁₁*p₁₂) + sqrt(4*(-p₁₂*t + p₁₁*p₁₂)^2 - 4*(p₁₁*t - (p₁₁)^2)*(p₂₂*t - (p₁₂)^2)))/(2*(p₁₁*t - (p₁₁)^2))
        r2 = (-(-2*p₁₂*t + 2*p₁₁*p₁₂) - sqrt(4*(-p₁₂*t + p₁₁*p₁₂)^2 - 4*(p₁₁*t - (p₁₁)^2)*(p₂₂*t - (p₁₂)^2)))/(2*(p₁₁*t - (p₁₁)^2))
        #r1 = (- p₁₂ + k*sqrt((p₁₁ * p₂₂ - (p₁₂)^2)/(p₁₁ - t)))/p₁₁
        #r2 = (- p₁₂ - k*sqrt((p₁₁ * p₂₂ - (p₁₂)^2)/(p₁₁ - t)))/p₁₁    
    end
    
    re1 = gh(r1,w1,w2,phi_k,Φᵢ,M)
    re2 = gh(r2,w1,w2,phi_k,Φᵢ,M)

    # z = lambda -> ForwardDiff.derivative(gh, lambda)
    # v = find_zeros(z,0,1)
    push!(timeValues1,gh(0,w1,w2,phi_k,Φᵢ,M))
    push!(timeValues1,gh(1,w1,w2,phi_k,Φᵢ,M))
    #v = find_zeros(z,0,1)
    #falls lambda nicht leer ist
    if r1 > 0.0 && r1 < 1.0
        push!(timeValues1,re1) 
    elseif r2 > 0.0 && r2 < 1.0
        push!(timeValues1,re2) 
    end 
    if isempty(timeValues1)
        return 0 
    end
    return min(timeValues1...)

    
end
#local solver for structured 3d tetrahedral mesh with pq-Formel 
function localSolver3D(i,f,d::Dict{Int, Float64},s,grid,M)
    timeValues = Array{Float64,1}()
    #man nimmt das erste element beispielsweise, schaut dann ob es ein converged verticy ist und rechnet dann
    #schaue bei welcher Triangle ich bin, also schaue Knoten dann identifiziere triangle dann edges 
    
    #man nimmt das erste element beispielsweise, schaut dann ob es ein converged verticy ist und rechnet dann
    #@time s = create_one_ring(i)
    otherNodes = deepcopy(s)
    counter = 0
    #schaue bei welcher Triangle ich bin, also schaue Knoten dann identifiziere triangle dann edges 
    while counter < (size(s)[1]-1)
        #prüfe bei jedem Triangle, ob betrachteter Knoten vorhanden ist, wenn ja rechne zeiten, wenn nein gehe zum nächsten dreieck 
        # zeiten vergleichen, wenn kleiner nehme das als wert für edge usw. 
        otherNodes = filter(!=(i),otherNodes)
        counter += 3
        if (size(otherNodes)[1] >= 3)
            # zeiten vergleichen, wenn kleiner nehme das als wert für edge usw. 
            #otherNodes = filter(!=(i), Tetrahedron_(j).nodes)
           # filtert den betrachteten Knoten um den anderen Knoten die Zeit zu betrachten 
           otherNodes_tet = [otherNodes[1], otherNodes[2], otherNodes[3]]
           otherNodes_tet_time = [d[otherNodes[1]], d[otherNodes[2]], d[otherNodes[3]]]
           idx_min1 = argmin(otherNodes_tet_time) #Node mit der kürzesten Zeit 
           node0 = otherNodes_tet[idx_min1]    
           deleteat!(otherNodes_tet, idx_min1)
           deleteat!(otherNodes_tet_time, idx_min1)
           idx_min2 = argmin(otherNodes_tet_time) #Node mit der kürzeren Zeit 
           node1 = otherNodes_tet[idx_min2]   #other Node
           deleteat!(otherNodes_tet, idx_min2)
           deleteat!(otherNodes_tet_time, idx_min2)
           node2 = otherNodes_tet[1]   #common Node
           phi_j = d[node0]   #vom Tetraeder der Knoten mit der geringsten Zeit bsp. vertex 1
           phi_k = d[node1] #other Vertex bsp. vertex 2
           Φₚ = d[node2] #common Vertex bsp. vertex 3
           popfirst!(otherNodes)
           popfirst!(otherNodes)
           popfirst!(otherNodes)
           if phi_j == 1000
               continue
           end
           
           e1_3 = abs.(calculateEdgeLength(getnodes(grid,node0), getnodes(grid,node2)))
           e2_3 = abs.(calculateEdgeLength(getnodes(grid,node1), getnodes(grid,node2)))
           e3_4 = abs.(calculateEdgeLength(getnodes(grid,node2), getnodes(grid,i)))

           a1 = (permutedims(e1_3)*M*e1_3)[1]
           a2 = (permutedims(e2_3)*M*e1_3)[1]
           a3 = (permutedims(e3_4)*M*e1_3)[1]
           b1 = (permutedims(e1_3)*M*e2_3)[1]
           b2 = (permutedims(e2_3)*M*e2_3)[1]
           b3 = (permutedims(e3_4)*M*e2_3)[1]
           c1 = (permutedims(e1_3)*M*e3_4)[1]
           c2 = (permutedims(e2_3)*M*e3_4)[1]
           c3 = (permutedims(e3_4)*M*e3_4)[1]
           a = permutedims([a1 a2 a3])
           b = permutedims([b1 b2 b3])
           c = permutedims([c1 c2 c3])

        #    a = permutedims([permutedims(e1_3)*M*e1_3 permutedims(e2_3)*M*e1_3 permutedims(e3_4)*M*e1_3])
        #    b = permutedims([permutedims(e1_3)*M*e2_3 permutedims(e2_3)*M*e2_3 permutedims(e3_4)*M*e2_3])
        #    c = permutedims([permutedims(e1_3)*M*e3_4 permutedims(e2_3)*M*e3_4 permutedims(e3_4)*M*e3_4])
           _M = [a b c]

           #Beide Gleichungen sind Ableitungen der Main-Gleichung 
           #Gleichung 2 nach lambda₂ umgeformt und dann in Gleichung 1 eingesetzt
           lambda₂(lambda₁) = (lambda₁*((phi_k-Φₚ)*b1 - (phi_j-Φₚ)*a1) + (phi_k-Φₚ)*b3 - (phi_j-Φₚ)*a3)/((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)
           zwischenschritt = (a1 - ((a1^2)/((phi_j-Φₚ)^2))) + ((((phi_k-Φₚ)*b1*a2 - (phi_j-Φₚ)*a1*a2)+((phi_k-Φₚ)*(b1^2) - (phi_j-Φₚ)*a1*b1))/((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)) - (((phi_k-Φₚ)*b1*2*a1*a2 - (phi_j-Φₚ)*a1*2*a1*a2)/(((phi_j-Φₚ)^2) * ((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2))) + ((((phi_k-Φₚ)*b1 - (phi_j-Φₚ)*a1)^2)*(b2 - ((a2^2)/(phi_j-Φₚ)^2))/(((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)^2))
           p = ((((phi_k-Φₚ)*b3*a2 - (phi_j-Φₚ)*a3*a2 + (phi_k-Φₚ)*b3*b1 - (phi_j-Φₚ)*a3*b1)/((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)) - (((phi_k-Φₚ)*b3*2*a1*a2)/(((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)*((phi_j-Φₚ)^2))) + (((phi_j-Φₚ)*a3*2*a1*a2)/(((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)*((phi_j-Φₚ)^2))) - ((2*a1*a3)/((phi_j-Φₚ)^2)) + c1 + a3 + ((((2*((phi_k-Φₚ)*b1 - (phi_j-Φₚ)*a1)*(phi_k-Φₚ)*b3) + (2*((phi_k-Φₚ)*b1 - (phi_j-Φₚ)*a1)*(-1*(phi_j-Φₚ)*a3)))*(b2 - ((a2^2)/(phi_j-Φₚ)^2)))/(((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)^2)) + (((((phi_k-Φₚ)*b1 - (phi_j-Φₚ)*a1)*b3) + (((phi_k-Φₚ)*b1 - (phi_j-Φₚ)*a1)*c2) + (((phi_k-Φₚ)*b1 - (phi_j-Φₚ)*a1)*(((-2*a2*a3)/((phi_j-Φₚ)^2)))))/((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)))/zwischenschritt
           q = ((((((phi_j-Φₚ)*a3)^2) + (((phi_k-Φₚ)*b3)^2) - ((phi_k-Φₚ)*(phi_j-Φₚ)*b3*a3*2))/((((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2))^2))*(b2 - ((a2^2)/(phi_j-Φₚ)^2)) + (((((phi_k-Φₚ)*(b3^2)) - (phi_j-Φₚ)*a3*b3)+ (((phi_k-Φₚ)*b3*c2) - (phi_j-Φₚ)*a3*c2) + (((phi_k-Φₚ)*b3*((-2*a2*a3)/(phi_j-Φₚ)^2)) - ((phi_j-Φₚ)*a3*((-2*a2*a3)/(phi_j-Φₚ)^2))))/((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)) + c3 - (a3/((phi_j-Φₚ)^2)))/zwischenschritt
           if (((p/2)^2 - q) < 0.0)
                #lambda₁ 
                lambda₁₁ = -1
                lambda₁₂ = -1
                #lambda₂  
                lambda₂₁ = -1
                lambda₂₂ = -1
           else 
                #lambda₁ wird berechnet 
                lambda₁₁ = -(p/2) + sqrt(((p/2)^2) - q)
                lambda₁₂ = -(p/2) - sqrt(((p/2)^2) - q)
                #lambda₂ wird berechnet 
                lambda₂₁ = lambda₂(lambda₁₁)
                lambda₂₂ = lambda₂(lambda₁₂)
           end 
           
            
            #falls lambda nicht leer ist
            if lambda₁₁ > 0.0 && lambda₁₁ < 1.0 && lambda₂₁ > 0.0 && lambda₂₁ < 1.0
                push!(timeValues,gh1(lambda₁₁, lambda₂₁,phi_j,phi_k,Φₚ,_M)) 
            elseif lambda₁₂ > 0.0 && lambda₁₂ < 1.0 && lambda₂₂ > 0.0 && lambda₂₂ < 1.0
                push!(timeValues,gh1(lambda₁₂,lambda₂₂,phi_j,phi_k,Φₚ,_M)) 
            end 
            e1_4 = abs.(calculateEdgeLength(getnodes(grid,node0), getnodes(grid,i)))
            e1_2 = abs.(calculateEdgeLength(getnodes(grid,node0), getnodes(grid,node1)))
            e2_4 = abs.(calculateEdgeLength(getnodes(grid,node1), getnodes(grid,i)))
            #localSolver2D_1 anwenden auf die drei faces
            t1 = localSolver2D_3(phi_j, phi_k, e1_4, e1_2,M) #face 1,2,4, vertex 1 und vertex 2 Zeiten 
            push!(timeValues,t1) 
            t2 = localSolver2D_3(phi_j, Φₚ, e1_4, e1_3,M) #face 1,3,4, vertex 1 und vertex 3 Zeiten 
            push!(timeValues,t2) 
            t3 = localSolver2D_3(phi_k, Φₚ, e2_4, e2_3,M) #face 2,3,4, vertex 2 und vertex 3 Zeiten 
            push!(timeValues,t3) 
    
            
        end    
    end
    if isempty(timeValues)
        return 0 
    end
    return min(timeValues...)
end
#main algorithm, where everything is put in together
function tetFIM3D(v,b,l,oneRing,grid,M,unique_oneRing)
    #1. Initialization
    d = Dict{Int, Float64}()
    for (i,ve) in enumerate(v)
        if(i in b)
            #travel Time 
            Φᵥ = 0
            push!(l,i)
        else
            Φᵥ = 1000
        end
        push!(d,i => Φᵥ)
    end
    #println(l)
    #Compute new solutions for l, active_List
    while !isempty(l)
        for i in l
            p = d[i]
            s = oneRing[i]
            #q = 0 
            q = localSolver3D(i,f,d,s,grid,M)
            #If not converged
            if p > q
                Φᵥ = q
                if(i ∉ b)  && (Φᵥ == 0)
                    Φᵥ = 1000
                end
                push!(d,i =>  Φᵥ)
            #If converged
            else
                #Check adjacent neighbor nodes for reactivation
                for inb in unique_oneRing[i]
                    if (d[inb] > d[i]) && (inb ∉ l) 
                        p = d[inb]
                        #q = 0
                        s = oneRing[inb]
                        q = localSolver3D(inb,f,d,s,grid,M)
                        if p > q 
                            Φᵥ = q
                            if(Φᵥ == 0)
                                Φᵥ = 1000
                            end
                            push!(d,inb => Φᵥ)
                            push!(l, inb)
                        end
                    end
                end
                filter!(e->e≠i,l) #remove activenode from list 
                #println(l)
            end
        end
    end
    # for (i,ve) in enumerate(v)
    #     for x in create_one_ring(i)
    #         if(x in b)
    #             push!(l,i)
    #         end
    #     end
    # end
    #return unique(l)

    #aws = Array{Float64,1}()
    #    for i in 1:6
    #        push!(aws,d[i])
    #    end
    
    
    return d
    #Am Ende sollte das Dictionary mit den Zeiten returned werden
end

#function call 
b = tetFIM3D(allVertices,seedVertices,activeList, oneRing,grid,M,unique_oneRing)
b[length(getnodes(grid))]
#create vtk
k = collect(keys(a[2][1]))[argmax(collect(values(a[2][1])))]
u = fill(0.0,a[2][1][k]+2)
for i in 1:k                                                               
    u[a[2][1][i]] = b[i]
end
VTKGridFile("my-solutionn", dh);


 #6 mal (2*2*2) = 48 ergibt eben diese 


 BenchmarkTools.DEFAULT_PARAMETERS.seconds = 200
 t1 = @benchmark tetFIM3D(allVertices,seedVertices,activeList, oneRing,grid,M,unique_oneRing) samples = 20
 popfirst!(t1.times)

x1 = mean(t1).time/(10^6)

df1 = DataFrame(MeshFineness = 2, Meanvalues = x1)
df2 = DataFrame(MeshFineness = 12, Meanvalues = x1)
append!(df1,df2)
# trace4 = box(dfY, y=:Zeitwerte_4, boxpoints="supectedoutliers",  boxmean=true,name = "cuPatchFIM_1.4.")
CSV.write("3D_CPU_Meanvalues.csv", df1)

 #Muss auch CPU processor angeben 

#2x2x2      isotrop
#12x12x12   isotrop 
#30x30x30   isotrop/anisotrop 


M = [1 0 0; 0 2 0; 0 0 4]

#2
x = 16.186/10^3
#7
y = 676.5177
#12
z = 7446.7686

# function nonLinearEquations(z)
#     lambda₁,lambda₂ = z
#     SVector(((abs(phi_k-Φₚ)*[lambda₁ lambda₂ 1]*b)[1])-((abs(phi_j-Φₚ)*[lambda₁ lambda₂ 1]*a)[1]), ((abs(phi_j-Φₚ)*sqrt(([lambda₁ lambda₂ 1]*_M * [lambda₁; lambda₂; 1])[1]))-(([lambda₁ lambda₂ 1]*a)[1])))
# end
# M = [1 0 0;
#      0 1 0;
#      0 0 1]
# e1_3 = calculateEdgeLength(getnodes(grid,1), getnodes(grid,3))
# e2_3 = calculateEdgeLength(getnodes(grid,2), getnodes(grid,3))
# e3_7 = calculateEdgeLength(getnodes(grid,3), getnodes(grid,7))

# a1 = (permutedims(e1_3)*M*e1_3)[1]
# a2 = (permutedims(e2_3)*M*e1_3)[1]
# a3 = (permutedims(e3_7)*M*e1_3)[1]
# b1 = (permutedims(e1_3)*M*e2_3)[1]
# b2 = (permutedims(e2_3)*M*e2_3)[1]
# b3 = (permutedims(e3_7)*M*e2_3)[1]
# c1 = (permutedims(e1_3)*M*e3_7)[1]
# c2 = (permutedims(e2_3)*M*e3_7)[1]
# c3 = (permutedims(e3_7)*M*e3_7)[1]
# a = permutedims([a1 a2 a3])
# b = permutedims([b1 b2 b3])
# c = permutedims([c1 c2 c3])

# a = permutedims([permutedims(e1_3)*M*e1_3 permutedims(e2_3)*M*e1_3 permutedims(e3_7)*M*e1_3])
# b = permutedims([permutedims(e1_3)*M*e2_3 permutedims(e2_3)*M*e2_3 permutedims(e3_7)*M*e2_3])
# c = permutedims([permutedims(e1_3)*M*e3_7 permutedims(e2_3)*M*e3_7 permutedims(e3_7)*M*e3_7])
# _M = [a b c]
# phi_j = 7
# phi_k = 7
# Φₚ = 8.5
# j->k->p 


# rts = roots(nonLinearEquations, IntervalBox(-10..10, 2))

# für pq-Formel lambda₂ in die pq formel einsetzen und nochmal nach lambda₁ umformen 
# p2(lambda₂) = (((((phi_j-Φₚ)^2)*a₂*lambda₂)+(((phi_j-Φₚ)^2))*a₃+(((phi_j-Φₚ)^2)*b₁*lambda₂)+(((phi_j-Φₚ)^2)*c₁)-(2*a₁*a₂*lambda₂)-(2*a₁*a₃))/((((phi_j-Φₚ)^2)*a₁)-(a₁)^2))
# q2(lambda₂) = (((((lambda₂^2)*((((phi_j-Φₚ)^2)*b₂)-(a₂^2))))+((lambda₂*((((phi_j-Φₚ)^2)*b₃)+(((phi_j-Φₚ)^2)* c₂)-(2*a₂*a₃))))+((((phi_j-Φₚ)^2)*c₃))-((a₃^2)))/((((phi_j-Φₚ)^2)*a₁)-(a₁)^2))
# lambda₂(lambda₁) = -((lambda₁*(((phi_k-Φₚ)/(phi_j-Φₚ))*b₁-a₁)+((phi_k-Φₚ)/(phi_j-Φₚ))*b₃-a₃)/(((phi_k-Φₚ)/(phi_j-Φₚ))*b₂-a₂))

# # analytische Lösung der Nullstellen für lambda₁
# zwischenschritt = (((phi_j-Φₚ)^2)*a₁ - (a₁)^2) + (((((phi_k-Φₚ)/(phi_j-Φₚ))*b₁ - a₁)/(((phi_k-Φₚ)/(phi_j-Φₚ))*b₂ - a₂)) * (((phi_j-Φₚ)^2)*a₂ + ((phi_j-Φₚ)^2)*b₁ - 2*a₁*a₂)) + ((((((phi_k-Φₚ)/(phi_j-Φₚ))*b₁ - a₁)^2) * (((phi_j-Φₚ)^2)*b₂ - (a₂)^2))/((((phi_k-Φₚ)/(phi_j-Φₚ))*b₂ - a₂)^2))
# p1 = (((((((phi_k-Φₚ)/(phi_j-Φₚ))*b₁ - a₁) * ((((phi_j-Φₚ)^2)*b₃) + (((phi_j-Φₚ)^2)*c₂) - 2*a₂*a₃)) + ((((phi_k-Φₚ)/(phi_j-Φₚ))*b₃-a₃)*(((phi_j-Φₚ)^2)*a₂ + ((phi_j-Φₚ)^2)*b₁ - 2*a₁*a₂)))/(((phi_k-Φₚ)/(phi_j-Φₚ))*b₂ - a₂)) + (((((phi_k-Φₚ)/(phi_j-Φₚ))*b₁ - a₁)*(((phi_k-Φₚ)/(phi_j-Φₚ))*b₃-a₃)*2*(((phi_j-Φₚ)^2)*b₂ - (a₂)^2))/((((phi_k-Φₚ)/(phi_j-Φₚ))*b₂ - a₂)^2)) + ((phi_j-Φₚ)^2)*a₃ + ((phi_j-Φₚ)^2)*c₁ - 2*a₁*a₃)/zwischenschritt
# q1 = ((((((((phi_k-Φₚ)/(phi_j-Φₚ))^2)*(b₃)^2)+(2*((phi_k-Φₚ)/(phi_j-Φₚ))*b₃*(-a₃))+((-a₃)^2))/((((phi_k-Φₚ)/(phi_j-Φₚ))*b₂ - a₂)^2))*(((phi_j-Φₚ)^2)*b₂ - (a₂)^2))+(((((phi_k-Φₚ)/(phi_j-Φₚ))*b₃-a₃)*(((phi_j-Φₚ)^2)*b₃ + ((phi_j-Φₚ)^2)*c₂ - 2*a₂*a₃))/(((phi_k-Φₚ)/(phi_j-Φₚ))*b₂ - a₂)) + (((phi_j-Φₚ)^2)*c₃) - (a₃)^2)/zwischenschritt
# lambda₁₁ = -(p1/2) + sqrt(((p1/2)^2) - q1)
# lambda₁₂ = -(p1/2) - sqrt(((p1/2)^2) - q1)
#um lambda₂ herauszubekommen setzen wir Nullstelle ein 
# lambda₂(lambda₁₁)
# lambda₂(lambda₁₂)


# [1 1 1]*_M

# analytisch lösen statt intervall methode
#wurzel kriege ich durch quadrieren weg für 3d tetraeder paper,
# analytisch lösen statt intervalmethode zu verwenden also statt numerisch
# indem nach einer variable aufgelöst werden
# beispiel, lamba1 = usw. 




#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++ hier richtige Lösung für 3D-Solver ++++++++++++++++++++++++++++++++++
#Beide Gleichungen sind Ableitungen der Main-Gleichung 
#Gleichung 2 nach lambda₂ umgeformt und dann in Gleichung 1 eingesetzt
# lambda₂(lambda₁) = (lambda₁*((phi_k-Φₚ)*b1 - (phi_j-Φₚ)*a1) + (phi_k-Φₚ)*b3 - (phi_j-Φₚ)*a3)/((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)
# zwischenschritt = (a1 - ((a1^2)/((phi_j-Φₚ)^2))) + ((((phi_k-Φₚ)*b1*a2 - (phi_j-Φₚ)*a1*a2)+((phi_k-Φₚ)*(b1^2) - (phi_j-Φₚ)*a1*b1))/((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)) - (((phi_k-Φₚ)*b1*2*a1*a2 - (phi_j-Φₚ)*a1*2*a1*a2)/(((phi_j-Φₚ)^2) * ((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2))) + ((((phi_k-Φₚ)*b1 - (phi_j-Φₚ)*a1)^2)*(b2 - ((a2^2)/(phi_j-Φₚ)^2))/(((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)^2))
# p = ((((phi_k-Φₚ)*b3*a2 - (phi_j-Φₚ)*a3*a2 + (phi_k-Φₚ)*b3*b1 - (phi_j-Φₚ)*a3*b1)/((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)) - (((phi_k-Φₚ)*b3*2*a1*a2)/(((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)*((phi_j-Φₚ)^2))) + (((phi_j-Φₚ)*a3*2*a1*a2)/(((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)*((phi_j-Φₚ)^2))) - ((2*a1*a3)/((phi_j-Φₚ)^2)) + c1 + a3 + ((((2*((phi_k-Φₚ)*b1 - (phi_j-Φₚ)*a1)*(phi_k-Φₚ)*b3) + (2*((phi_k-Φₚ)*b1 - (phi_j-Φₚ)*a1)*(-1*(phi_j-Φₚ)*a3)))*(b2 - ((a2^2)/(phi_j-Φₚ)^2)))/(((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)^2)) + (((((phi_k-Φₚ)*b1 - (phi_j-Φₚ)*a1)*b3) + (((phi_k-Φₚ)*b1 - (phi_j-Φₚ)*a1)*c2) + (((phi_k-Φₚ)*b1 - (phi_j-Φₚ)*a1)*(((-2*a2*a3)/((phi_j-Φₚ)^2)))))/((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)))/zwischenschritt
# q = ((((((phi_j-Φₚ)*a3)^2) + (((phi_k-Φₚ)*b3)^2) - ((phi_k-Φₚ)*(phi_j-Φₚ)*b3*a3*2))/((((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2))^2))*(b2 - ((a2^2)/(phi_j-Φₚ)^2)) + (((((phi_k-Φₚ)*(b3^2)) - (phi_j-Φₚ)*a3*b3)+ (((phi_k-Φₚ)*b3*c2) - (phi_j-Φₚ)*a3*c2) + (((phi_k-Φₚ)*b3*((-2*a2*a3)/(phi_j-Φₚ)^2)) - ((phi_j-Φₚ)*a3*((-2*a2*a3)/(phi_j-Φₚ)^2))))/((phi_j-Φₚ)*a2 - (phi_k-Φₚ)*b2)) + c3 - (a3/((phi_j-Φₚ)^2)))/zwischenschritt
# #lambda₁ wird berechnet 
# lambda₁₁ = -(p/2) + sqrt(((p/2)^2) - q)
# lambda₁₂ = -(p/2) - sqrt(((p/2)^2) - q)
# #lambda₂ wird berechnet 
# lambda₂₁ = lambda₂(lambda₁₁)
# lambda₂₂ = lambda₂(lambda₁₂)




# timeValues = Array{Float64,1}()
# #man nimmt das erste element beispielsweise, schaut dann ob es ein converged verticy ist und rechnet dann
# #@time s = create_one_ring(i)
# otherNodes = deepcopy(s)
# a = 0
# #schaue bei welcher Triangle ich bin, also schaue Knoten dann identifiziere triangle dann edges 
# while a < (size(s)[1]-1)
#     #prüfe bei jedem Triangle, ob betrachteter Knoten vorhanden ist, wenn ja rechne zeiten, wenn nein gehe zum nächsten dreieck 
#     # zeiten vergleichen, wenn kleiner nehme das als wert für edge usw. 
#     a += 1
#     if (size(otherNodes)[1] >= 2)
    
#         try
#             push!(timeValues,gh(0))
#             push!(timeValues,gh(1))
#             #v = find_zeros(z,0,1)
#             #falls lambda nicht leer ist
#             if r1 > 0.0 && r1 < 1.0
#                 push!(timeValues,gh(r1)) 
#             elseif r2 > 0.0 && r2 < 1.0
#                 push!(timeValues,gh(r2)) 
#             else
#                 lambda = 0
#                 #Randwerte 0 und 1 betrachten, da in der Range [0;1] keine Nullstellen gefunden wurden
#                 if gh(0) > gh(1)
#                     Φᵥ = gh(1)
#                     push!(timeValues,Φᵥ)
#                 else
#                     Φᵥ = gh(0)
#                     push!(timeValues,Φᵥ)
#                 end
#             end
#         catch
#             #falls lambda nicht in der Range von [0;1] ist 
#             lambda = 0
#             #Randwerte betrachten 
#             if gh(0) > gh(1)
#                 Φᵥ = gh(1)
#                 push!(timeValues,Φᵥ)
#             else
#                 Φᵥ = gh(0)
#                 push!(timeValues,Φᵥ)
#             end
#         end
#     end    
# end
# if isempty(timeValues)
#     return 0 
# end
# return min(timeValues...)