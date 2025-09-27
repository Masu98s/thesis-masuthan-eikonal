include("../gridMod2D.jl")
include("../triangleMod2D.jl")


using Ferrite
using Roots, ForwardDiff
using Plots
using BenchmarkPlots, StatsPlots
using DataFrames
using BenchmarkTools
using FerriteGmsh
using .Triangle_Mod
using .Grid2D_Mod


#random function
function fi(x) 
    y = rand(1:10) * 0.001
    x + rand(0.001:y:0.03)
end

# connect obtuse Angle with neighbouring triangles' node 
function fixObtuseAngle2D(oT,grid, top)
    for (i,j) in oT
        patch = getcells(top.cell_neighbor[i])
        for p in patch 
            x = filter(xi->xi!=j, getcells(grid)[i].nodes)
            if((x[1] in getcells(grid)[p].nodes) && (x[2] in getcells(grid)[p].nodes))
                #connect with node and if still obtuse repeat with this triangle and two new nodes 
                y1 = filter(yi->yi!=x[1] && yi!=x[2], getcells(grid)[p].nodes)
                push!(getcells(grid),Triangle((y1[1],j,x[1])))
                push!(getcells(grid),Triangle((y1[1],j,x[2])))
            end 
        end
    end 
end  

# immer mit alten Werten rechnen aktualisieren beim solver, beispiel 1000.0 beibehalten bevor geupdatet 

#local solver for structured 2d triangle mesh  
function localSolver2D_1(i,f,d::Dict{Int, Float64},s,grid)
    timeValues = Array{Float64,1}()
    #man nimmt das erste element beispielsweise, schaut dann ob es ein converged verticy ist und rechnet dann
    #@time s = create_one_ring(i)
    otherNodes = deepcopy(s)
    a = 0
    #schaue bei welcher Triangle ich bin, also schaue Knoten dann identifiziere triangle dann edges 
    while a < (size(s)[1]-1)
        #prüfe bei jedem Triangle, ob betrachteter Knoten vorhanden ist, wenn ja rechne zeiten, wenn nein gehe zum nächsten dreieck 
        # zeiten vergleichen, wenn kleiner nehme das als wert für edge usw. 
        a += 1
        if (size(otherNodes)[1] >= 2)
                # filtert den betrachteten Knoten um den anderen Knoten die Zeit zu betrachten 
                # hier nochmal schauen wegen othernodes können auch nicht im selebn dreieck liegen 
            if (d[otherNodes[1]] < d[otherNodes[2]])
                node1 = otherNodes[1]   #node1 ist der Node mit der kürzeren Zeit als node2, dies ist wichtig um die Gleichung aus dem Paper zu erfüllen
                node2 = otherNodes[2]
                phi_k = d[otherNodes[1]]
                phi_j = d[otherNodes[2]]  
                
                #speedParam(lambda) = abs(calculateEdgeLength(getnodes(grid,otherNodes[1]), getnodes(grid,i)) - lambda*calculateEdgeLength(getnodes(grid,otherNodes[1]), getnodes(grid,otherNodes[2]))) 
                #return phi_k, phi_j
            else
                node1 = otherNodes[2]   #hier falls der andere Node eine kürzere Zeit hatte 
                node2 = otherNodes[1]
                phi_k = d[otherNodes[2]]
                phi_j = d[otherNodes[1]]
                #speedParam(lambda) = abs(calculateEdgeLength(getnodes(grid,otherNodes[2]), getnodes(grid,i)) - lambda*calculateEdgeLength(getnodes(grid,otherNodes[2]), getnodes(grid,otherNodes[1])))
                #return phi_k, phi_j
            end
            popfirst!(otherNodes) #emtferne immer den ersten Array-Eintrag 
            if phi_k == 1000
                continue
            end
            
            c1 = abs.(calculateEdgeLength(getnodes(grid, node1), getnodes(grid,i)))
            c2 = abs.(calculateEdgeLength(getnodes(grid,node1), getnodes(grid, node2)))
            # speed(lambda) = c1 - (lambda*c2) 
            #konvex, konkav schauen, es kann sein, dass er nullstellen findet jedoch die zeit ein maxima ist, deswegen nochmal zweite ableitung schauen, 
            # aber dadurch, dass Speedfunction immer positiv ist, ist zweite Ableitung immer positiv, sodass wir immer einen Tiefpunkt erhalten 
            speedd(lambda) = sqrt((c1[1]-lambda*c2[1])^2 + (c1[2]-lambda*c2[2])^2)
            #p1 = abs(phi_k-phi_j)+(f*(((c1[1]*c2[1]) + (c1[2]*c2[2]))/((c2[1])^2 + (c2[2])^2)))
            # u2 = (((c2[2]^2 +c2[1]^2)^2) *((f^2)/abs(phi_k-phi_j)^2) - (c2[1]^2 + c2[2]^2))
            # p2 = (((2*(f^2)*(c2[1]^2 + c2[2]^2)*(-c1[2]*c2[2] - c1[1]*c2[1]))/(abs(phi_k-phi_j)^2))+2*c1[1]*c2[1]+2*c1[2]*c2[2])/u2
            # q2 = ((((f^2)*(2*c1[1]*c2[1]*c1[2]*c2[2] + (c1[1]*c2[1])^2 + (c1[2]*c2[2])^2))/(abs(phi_k-phi_j)^2)) - (c1[1]^2) - (c1[2]^2))/u2
            
            x_1 = c1[1]
            x_2 = c2[1]
            y_1 = c1[2]
            y_2 = c2[2]
            t = phi_k - phi_j
            if ((f^2 * x_1^2 * y_2^4 * abs(t)^2 - 2 * f^2 *  x_1 * x_2 * y_1 * y_2^3 * abs(t)^2 + f^2 * x_2^4 * y_1^2 * abs(t)^2 + f^2 * x_1^2 * x_2^2 * y_2^2 * abs(t)^2 + f^2 * x_2^2 * y_1^2 * y_2^2 * abs(t)^2 - 2 * f^2 * x_1 * x_2^3 * y_1 * y_2 * abs(t)^2 - x_2^2 * y_1^2 * abs(t)^4 - x_1^2 * y_2^2 * abs(t)^4 + 2 * x_1 * x_2 * y_1 * y_2 * abs(t)^4) < 0.0)
                r1 = -1.0
                r2 = -1.0 
            else
                r1 = (-sqrt(f^2 * x_1^2 * y_2^4 * abs(t)^2 - 2 * f^2 *  x_1 * x_2 * y_1 * y_2^3 * abs(t)^2 + f^2 * x_2^4 * y_1^2 * abs(t)^2 + f^2 * x_1^2 * x_2^2 * y_2^2 * abs(t)^2 + f^2 * x_2^2 * y_1^2 * y_2^2 * abs(t)^2 - 2 * f^2 * x_1 * x_2^3 * y_1 * y_2 * abs(t)^2 - x_2^2 * y_1^2 * abs(t)^4 - x_1^2 * y_2^2 * abs(t)^4 + 2 * x_1 * x_2 * y_1 * y_2 * abs(t)^4) - x_1 * x_2 * abs(t)^2 - y_1 * y_2 * abs(t)^2 + f^2 * x_2^2 * y_1 * y_2 + f^2 * x_1 * x_2 * y_2^2 + f^2 * x_1 * x_2^3 + f^2 *  y_1 * y_2^3)/(-x_2^2 * abs(t)^2 - y_2^2 * abs(t)^2 + 2 * f^2 * x_2^2 * y_2^2 + f^2 * x_2^4 + f^2 * y_2^4)
                r2 = (sqrt(f^2 * x_1^2 * y_2^4 * abs(t)^2 - 2 * f^2 *  x_1 * x_2 * y_1 * y_2^3 * abs(t)^2 + f^2 * x_2^4 * y_1^2 * abs(t)^2 + f^2 * x_1^2 * x_2^2 * y_2^2 * abs(t)^2 + f^2 * x_2^2 * y_1^2 * y_2^2 * abs(t)^2 - 2 * f^2 * x_1 * x_2^3 * y_1 * y_2 * abs(t)^2 - x_2^2 * y_1^2 * abs(t)^4 - x_1^2 * y_2^2 * abs(t)^4 + 2 * x_1 * x_2 * y_1 * y_2 * abs(t)^4) - x_1 * x_2 * abs(t)^2 - y_1 * y_2 * abs(t)^2 + f^2 * x_2^2 * y_1 * y_2 + f^2 * x_1 * x_2 * y_2^2 + f^2 * x_1 * x_2^3 + f^2 *  y_1 * y_2^3)/(-x_2^2 * abs(t)^2 - y_2^2 * abs(t)^2 + 2 * f^2 * x_2^2 * y_2^2 + f^2 * x_2^4 + f^2 * y_2^4)
            end
            
           

            # if(isnan(p2) || isnan(q2) || !isfinite(p2) || !isfinite(q2) || (((p2/2)^2)-q2) < 0.0)
            #     r1 = 1000.0
            #     r2 = 1000.0
            # else
            #       #pq-Formel
            #       r1 = -(p2/2) + sqrt(((p2/2)^2)-q2)
            #       r2 = -(p2/2) - sqrt(((p2/2)^2)-q2)
            # end 
            # zk(lambda) = (f*(-c2[2]*(c1[2]-c2[2]*lambda)-c2[1]*(c1[1]-c2[1]*lambda)))+abs(phi_k-phi_j)*(sqrt((c1[2]-c2[2]*lambda)^2+(c1[1]-c2[1]*lambda)^2))
            # zk2(lambda) = -((f*(lambda*((c2[2]^2)+(c2[1]^2)) -c1[2]*c2[2] - c1[1]*c2[1]))/abs(phi_k-phi_j)) -(sqrt(((c1[2]^2) - (2*c1[2]*c2[2]*lambda) + (c2[2]*lambda)^2) + (c1[1]^2 - (2*c1[1]*c2[1]*lambda) + (c2[1]*lambda)^2)))
            # zk3(lambda) = (((f^2)*((lambda^2)*((c2[2]^2 + c2[1]^2)^2) + lambda * (2*(c2[2]^2 + c2[1]^2)*(-c1[2]*c2[2]-c1[1]*c2[1])) + 2*c1[1]*c2[1]*c1[2]*c2[2] + (c1[1]^2 * c2[1]^2) + (c1[2]^2 * c2[2]^2)))/(abs(phi_k-phi_j)^2)) -((lambda^2)*(c2[1]^2 + c2[2]^2) + lambda*(-2*c1[1]*c2[1] -2*c1[2]*c2[2]) + c1[1]^2 + c1[2]^2)
            # zk4(lambda) = (lambda^2)*(((c2[2]^2 +c2[1]^2)^2) *((f^2)/abs(phi_k-phi_j)^2) - (c2[1]^2 + c2[2]^2)) + lambda*(((2*(f^2)*(c2[1]^2 + c2[2]^2)*(-c1[2]*c2[2] - c1[1]*c2[1]))/(abs(phi_k-phi_j)^2))+2*c1[1]*c2[1]+2*c1[2]*c2[2]) + ((((f^2)*(2*c1[1]*c2[1]*c1[2]*c2[2] + (c1[1]*c2[1])^2 + (c1[2]*c2[2])^2))/(abs(phi_k-phi_j)^2)) - (c1[1]^2) - (c1[2]^2))
            
            #h = (lambda^2)*((c2[2]^2 + c2[1]^2)^2) + lambda * (2*(c2[2]^2 + c2[1]^2)*(-c1[2]*c2[2]-c1[1]*c2[1])) + 2*c1[1]*c2[1]*c1[2]*c2[2] + (c1[1]^2 * c2[1]^2) + (c1[2]^2 * c2[2]^2)
            #lambda = find_zeros(zk4,0,1) #falls es mehrere Nullstellen gibt
            #speed function ist eigentlich konstant über alle dreiecke verteilt, weil es isotrop ist der Körper. Aber der kann auch variabel sein, dafür muss man
            #für jede verschiedene Speedfunction die Gesamt funktion zur Berechnung der Traveltime ändern und anders ableiten usw. !!!!!!!!!!!! 
            
            # g(lambda) = (lambda*abs(phi_k-phi_j))+phi_k+(f*speedd(lambda)) #Function zur Ableitung, weil abs() Probleme macht
            gh(lambda) = lambda*abs(phi_k-phi_j)+phi_k+(f*sqrt((c1[1]-lambda*c2[1])^2 + (c1[2]-lambda*c2[2])^2)) #Hilfsfunction zur Berechnung
            # # g(lambda) = (lambda*abs(phi_k-phi_j))+phi_k+(combine(lambda)*norm(speed(lambda))) #Function zur Ableitung, weil abs() Probleme macht
            # # gh(lambda) = (lambda*abs(phi_k-phi_j))+phi_k+(combine(lambda)*norm(speed(lambda))) #Hilfsfunction zur Berechnung
            #z = lambda -> ForwardDiff.derivative(gh, lambda)
            #v = find_zeros(z,0,1)
            try
                push!(timeValues,gh(0))
                push!(timeValues,gh(1))
                #v = find_zeros(z,0,1)
                #falls lambda nicht leer ist
                if r1 > 0.0 && r1 < 1.0
                    push!(timeValues,gh(r1)) 
                elseif r2 > 0.0 && r2 < 1.0
                    push!(timeValues,gh(r2)) 
                else
                    lambda = 0
                    #Randwerte 0 und 1 betrachten, da in der Range [0;1] keine Nullstellen gefunden wurden
                    if gh(0) > gh(1)
                        Φᵥ = gh(1)
                        push!(timeValues,Φᵥ)
                    else
                        Φᵥ = gh(0)
                        push!(timeValues,Φᵥ)
                    end
                end
            catch
                #falls lambda nicht in der Range von [0;1] ist 
                lambda = 0
                #Randwerte betrachten 
                if gh(0) > gh(1)
                    Φᵥ = gh(1)
                    push!(timeValues,Φᵥ)
                else
                    Φᵥ = gh(0)
                    push!(timeValues,Φᵥ)
                end
            end
        end    
    end
    if isempty(timeValues)
        return 0 
    end
    return min(timeValues...)
end
#allVertices,seedVertices,activeList, oneRing,f,grid
#main algorithm, where everything is put in together 
function meshFIM(v,b,l,oneRing,f,grid)
    #v,b,l,oneRing,f,grid = allVertices,seedVertices,activeList, oneRing,f,grid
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
    #findall(x->x!=1000.0,d)
    #println(l)
    #Compute new solutions for l, active_List
    while !isempty(l)
        for i in l
            p = d[i]
            s = oneRing[i]
            #q = 0 
            q = localSolver2D_1(i,f,d,s,grid)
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
                for inb in oneRing[i]
                    if (d[inb] > d[i]) && (inb ∉ l) 
                        p = d[inb]
                        #q = 0
                        s = oneRing[inb]
                        q = localSolver2D_1(inb,f,d,s,grid)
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
        #findall(x->x!=1000.0,d)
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

#create vtk
function createVtk(output, a, dh)
    k = collect(keys(a[2][1]))[argmax(collect(values(a[2][1])))] #get highest key-value 
    u = fill(0.0,a[2][1][k]+1)
    for i in 1:k
        u[a[2][1][i]] = output[i]
    end
    VTKGridFile("my-solutionn", dh);
end

#Hauptausführungslogik 
function main()
    #grid, hier festlegen wie fein das Gitter sein soll, je höher die Zahl desto feiner das Mesh 
    #structured grid 

    tri_grid = triangle_grid(70,70)
    grid = tri_grid[1]
    a = tri_grid[2]
    dh = tri_grid[3] 
  

    #unstructured grid
    # u_tri_grid = unstructured_triangle_grid(30,30,fi)
    # grid = u_tri_grid[1]
    # a = u_tri_grid[2]
    # dh = u_tri_grid[3]
    # top = ExclusiveTopology(grid)

    c_u_tri_grid = copyGrid(70,70,grid)
    cGrid = c_u_tri_grid[1]
    c_a = c_u_tri_grid[2]
    c_dh = c_u_tri_grid[3] 

    # #obtuse Angles fixen 
    # default_amountOfCells = length(getcells(grid))
    # k = 1
    # oT = getAllObtuseTriangles(k, grid)
    # if (length(oT) != 0)
    #     fixObtuseAngle2D(oT,grid,top)
    #     oT = getAllObtuseTriangles(default_amountOfCells+1,grid) 
    #     default_amountOfCells = length(getcells(grid))
    # end 
    
    # u = Array{Int64}(undef,3000)
    
    # vtk_grid("my-solutionn", dh) do vtk
    #     vtk_point_data(vtk, dh, u)
    # end

    #all vertices
    allVertices = getnodes(grid)
    #seed vertices
    seedVertices = [1]
    #active list 
    activeList = Array{Int,1}()

    #speed function
    #f(x) = x/2
    f = 1

    #OneRing 
    oneRing = create_one_ring2D(grid)

    #Hauptalgorithmus 
    output = meshFIM(allVertices,seedVertices,activeList, oneRing,f,grid)

    #Output-Datei erstellen für das Mesh 
    createVtk(output, c_a, c_dh)

    return output[length(getnodes(grid))] 
end 

main()

 
#Quadrat muss so bleiben, bei unstruktiert müssen die inneren Knoten verändert werden, Wellenzeit muss auch gleich bleiben bei allen Gitterzeiten, 
#Unittest bei verschieden Gittern Zeit bleibt gleich, bei anderen Gittern mal auf die Zeit achten, Zeit bleibt oben links und unten rechts sind gleich beide immer 2.0 


#obtuse angle Knoten mit dem gegenüberliegenden Knoten vom Nachbar Triangle verbinden 
#hier auf angle schauen, von dem Node, wo der obtuse angle vorzufinden ist, wird ein Strich durchgezogen zum gegenüberliegenden edge 
#entweder wird auf dem edge ein neuer knoten gebildet oder mit dem gegenüberliegenden knoten verbunden, achte auf randbedingungen, da man 
#dort keine knoten von anderen dreiecken hat  




# BENCHMARKING 

# Functions 
# function main_Benchmarking(N,K)
#     #grid, hier festlegen wie fein das Gitter sein soll, je höher die Zahl desto feiner das Mesh 
#     #structured grid 

#     tri_grid = triangle_grid(N,K)
#     grid = tri_grid[1]
#     a = tri_grid[2]
#     dh = tri_grid[3] 
  

#     #unstructured grid
#     # u_tri_grid = unstructured_triangle_grid(30,30,fi)
#     # grid = u_tri_grid[1]
#     # a = u_tri_grid[2]
#     # dh = u_tri_grid[3]
#     # top = ExclusiveTopology(grid)

#     c_u_tri_grid = copyGrid(N,K,grid)
#     cGrid = c_u_tri_grid[1]
#     c_a = c_u_tri_grid[2]
#     c_dh = c_u_tri_grid[3] 

#     #obtuse Angles fixen 
#     default_amountOfCells = length(getcells(grid))
#     k = 1
#     oT = getAllObtuseTriangles(k, grid)
#     if (length(oT) != 0)
#         fixObtuseAngle2D(oT,grid,top)
#         oT = getAllObtuseTriangles(default_amountOfCells+1,grid) 
#         default_amountOfCells = length(getcells(grid))
#     end 
    
#     # u = Array{Int64}(undef,3000)
    
#     # vtk_grid("my-solutionn", dh) do vtk
#     #     vtk_point_data(vtk, dh, u)
#     # end

#     #all vertices
#     allVertices = getnodes(grid)
#     #seed vertices
#     seedVertices = [1]
#     #active list 
#     activeList = Array{Int,1}()

#     #speed function
#     #f(x) = x/2
#     f = 1

#     #OneRing 
#     oneRing = create_one_ring2D(grid)

#     #Hauptalgorithmus 
#     output = meshFIM(allVertices,seedVertices,activeList, oneRing,f,grid)

    
#     #Output-Datei erstellen für das Mesh 
#     createVtk(output, c_a, c_dh)

#     return output[length(getnodes(grid))] 
# end 


# BenchmarkTools.DEFAULT_PARAMETERS.seconds = 50
# t1 = @benchmark main() samples = 100

# df = DataFrame(Zeitwerte = t1.times)

# M = median(t1).time
# [M],label="median"
# @df df boxplot(:Zeitwerte, fillalpha=0.75, linewidth=2, label = "main")
# p2 = @df df plot(:Zeitwerte)
# hline!(p2, [4])
# boxplot(t)
# boxplot!(t)

# k = @df df boxplot(

# :Zeitwerte,
# xdraw_arrow = true,
# xticks = ([0:1:3;])
# )
# yticks!([2*10^8:1:3*10^8;], ["min", "zero", "max"])
# plot!(k,
#     xlabel = "my label",
#     xlims = (0,10),
#     xticks = 0:0.5:10,
#     xscale = :log,
#     xflip = true,
#     xtickfont = font(20, "Courier")
# )

# boxplot[:xaxis]



# plot!([MainUp], title="Benchmarking results: PatchFIM", label= "MainUp", marker = "o",markersize= 4, legendfont=font(7))


# dump(b)
# BenchmarkTools.median(b)




# #1. Benchmarking main()
# io = IOContext(stdout, :histmin=>200000000, :histmax=>400000000, :logbins=>true)
# b = @benchmark main() gctrial=true seconds=5;
# show(io, MIME("text/plain"), b)
