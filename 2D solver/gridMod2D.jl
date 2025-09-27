module Grid2D_Mod

include("triangleMod2D.jl")
export triangle_grid, create_one_ring2D, create_PatchOneRing, convertPartionsintoMatrix, gridPartioning, unstructured_triangle_grid, getAllObtuseTriangles, copyGrid, getAngleFromCurrentVertex, parallel_create_PatchOneRing, parallel_create_PatchOneRing_New

using Ferrite, CUDA
using FerriteGmsh
using Metis 
using .Triangle_Mod

# create a grid  
function triangle_grid(N,K)
    grid = generate_grid(Triangle, (N, K));
    dh = DofHandler(grid)
    add!(dh, :u, Lagrange{RefTriangle, 1}()^2)
    a = Ferrite.__close!(dh)
    return grid, a, dh 
end 

#transform grid nodes to a random grid nodes
function transformation(g::Ferrite.AbstractGrid, f::Function)
    din = Dict{Int64,Node{2,Float64}}()
    for i in 1:size(g.nodes)[1]
        if((abs(g.nodes[i].x[1]) != 1.0) && (abs(g.nodes[i].x[2]) != 1.0))
            push!(din,i => g.nodes[i])
        end
    end
    for (key,value) in din
        g.nodes[key] = Node((f(g.nodes[key].x[1]),f(g.nodes[key].x[2])))
    end
    
    return g
end

function copyGrid(N,K,grid)
    cGrid = generate_grid(Triangle, (N, K));
    for i in 1:size(grid.nodes)[1]
        cGrid.nodes[i] = grid.nodes[i]
    end
    for i in 1:size(grid.cells)[1]
        cGrid.cells[i] = grid.cells[i]
    end
    dh = DofHandler(cGrid)
    add!(dh, :u, Lagrange{RefTriangle, 1}()^2)
    a = Ferrite.__close!(dh)
    return cGrid, a, dh
end
#create unstructured grid
function unstructured_triangle_grid(N,K,f)
    grid = generate_grid(Triangle, (N, K));
    u_grid = transformation(grid,f)
    dh = DofHandler(u_grid)
    push!(dh, :u, 2, Lagrange{2, RefTetrahedron,1}())
    a = Ferrite.__close!(dh)
    return u_grid, a, dh 
end 

#grid = saved_file_to_grid("C:\\Users\\masut\\Documents\\Bachelorarbeit\\GitLabRepo\\thesis-masuthan-reaction-eikonal\\EllipsoidalLeftVentricle.msh")

#Methoden rund um 2D_Mesh 

#create OneRing from every vertex 
function create_one_ring2D(grid) 
    d = Dict{Int, Array{Int,1}}()
    a1 = enumerate(getcells(grid))
    #maxnodescount
    #mNC = size(getnodes(grid))[1]

    #vertices connected to vi by an edge
    for(i,cell) in a1
        z1 = Triangle_(i,grid).nodes 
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

# #Angle from vertex vx, j is current TriangleIndex and x is current node 
# function getAngleFromCurrentVertex(j, x, grid)
#     z = 1
#     for i in Triangle_(j,grid).nodes 
#         if(x in Triangle_(j,grid).nodes)
#             if(i == x)
#                 return Triangle_(j,grid).angles[z]
#             end 
#             z= z + 1
#         end
#     end
# end

# #obtuse? 
# function obtuse(j,x,grid)
#     if(floor(getAngleFromCurrentVertex(j,x,grid)) > 90.0)
#         return true
#     else
#         return false
#     end
# end

# #return all obtuseTriangleIndices and their obtuse angleVertex in a dict, k is the start value for the range  
# function getAllObtuseTriangles(k,grid)
#     d = Dict{Int64,Int64}()
#     for i in k:size(getcells(grid))[1]
#         for j in 1:3
#             if(obtuse(i,getcells(grid)[i].nodes[j],grid))
#                 push!(d,i => getcells(grid)[i].nodes[j])
#             end
#         end
#     end
#     return d
# end
# #fix obtuse triangles to acute 
# function fix_obtuse_angle(j,x)
#     if(!obtuse(j,i))
#         otherNodes = filter(!=(i), Triangle_(j,grid).nodes)
#     else
#         allNewAcuteTriangles = Dict{Int,Int}()
#         while(obtuse(j,i))
#             otherNodes = filter(!=(i), Triangle_(j,grid).nodes)
#             try
#                 if(otherNodes in Triangle(j+1).nodes || otherNodes in Triangle(j-1).nodes)
                    
#                 end
#             catch

#             end
            
#         end
#     end
# end

#### GPU ######
#Partionierung: Greedy algorithm for coloring a grid such that no two cells with the same node
#Lass eine andere Partionierung verwenden
function create_partitioning(grid::Grid{dim,C,T}, grid_topology::ExclusiveTopology, n_partitions, partition_alg) where {dim,C,T}
    N = getncells(grid)
    @assert N > 0
    
    if n_partitions == 1
        return ones(N)
    end

    # Set up the element connectivity graph
    xadj = Vector{Metis.idx_t}(undef, N+1)
    xadj[1] = 1
    adjncy = Vector{Metis.idx_t}(undef, 0)
    @inbounds for i in 1:N
        n_neighbors = 0
        for neighbor ∈ getneighborhood(grid_topology, grid, CellIndex(i))
            push!(adjncy, neighbor)
            n_neighbors += 1
        end
        xadj[i+1] = xadj[i] + n_neighbors
    end

    # Generate a partitioning
    return Metis.partition(
        Metis.Graph(
            Metis.idx_t(N),
            xadj,
            adjncy
        ),
        n_partitions;
        alg=partition_alg
    )
end 
#Grid wird partioniert 
function gridPartioning(n_partitions,partition_alg,grid)
    parts = create_partitioning(grid,ExclusiveTopology(grid),n_partitions,partition_alg)
    a = Array{Array{Int64,1},1}()

    for i in 1:n_partitions 
        push!(a,findall(x->x == i,Vector{Int64}(parts)))
    end

    return a
end 

#divide in the vtk-file grid into N partions and convert these N partions into a matrix 
function convertPartionsintoMatrix(partions, partionsM, dh)
    # Erstellen Sie eine VTK-Datei
    vtk_file = VTKGridFile("my-solutionn", dh)

    # Konvertieren Sie partions in ein eindimensionales Array
    flat_partions = vcat(partions...)

    # Schreiben Sie die Zellendaten in die VTK-Datei
    write_cell_data(vtk_file, flat_partions, "colors")

    # Aktualisieren Sie die Matrix partionsM
    for i in 1:(size(partions)[1])
        for j in 1:(size(partions[i])[1])
            partionsM[i, j] += partions[i][j]
        end
    end

    return partionsM
end

#merge Triangle nodes from Patches
function mergeTriangleNodesfromPatch(all_patches,grid)
    a = Array{Int64,1}()
    b = Array{Array{Int64},1}()
    for i in 1:size(all_patches)[1]
        for j in all_patches[i,:]
            if j != 0
                for k in 1:3
                    push!(a,getcells(grid, j).nodes[k])
                end 
            else
                push!(a,0)
            end     
        end
        push!(b,unique(a))
        a = Array{Int64,1}()
    end 
    return b
end 

#merge Triangle nodes from Patches in parallel
function parallel_mergeAllTriangleNodesfromPatch(d_all_patches,d_cells,allTriangleNodesFromPatch_Array,amountOfTriangleinOnePatch,sizeAllPatches, additionalBlocksPerPatch,threadsPerBlock)
    #tid = (threadIdx().x - 1) 
    tid = (threadIdx().x - 1) + (blockIdx().x - 1) * blockDim().x
    bid = blockIdx().x
    totalThreads = blockDim().x * gridDim().x
    tid1 = (tid)%(threadsPerBlock*additionalBlocksPerPatch)
    if (tid1 + 1 > amountOfTriangleinOnePatch)
        #@cuprintln("thread $tid, block $bid, totalThreads $totalThreads")
        return nothing 
    end
    bid1 = floor(Int,(bid-1)/additionalBlocksPerPatch)+1
    
    if d_all_patches[bid1,tid1 + 1] != 0
        allTriangleNodesFromPatch_Array[bid1, (tid1*3)+1] = d_cells[d_all_patches[bid1,tid1 + 1]].nodes[1]
        allTriangleNodesFromPatch_Array[bid1, (tid1*3)+2] = d_cells[d_all_patches[bid1,tid1 + 1]].nodes[2]
        allTriangleNodesFromPatch_Array[bid1, (tid1*3)+3] = d_cells[d_all_patches[bid1,tid1 + 1]].nodes[3]
    end
    return nothing
end   

function parallel_mergeTriangleNodesfromPatchAndUnique(blocksPerGrid, threadsPerBlock, d_all_patches, d_cells, d_allTriangleNodesFromPatch_Array, amountOfTriangleinOnePatch, sizeAllPatches, additionalBlocksPerPatch)
    # CUDA-Kernel ausführen
    @cuda blocks = blocksPerGrid threads = threadsPerBlock parallel_mergeAllTriangleNodesfromPatch(
        d_all_patches, d_cells, d_allTriangleNodesFromPatch_Array, amountOfTriangleinOnePatch, sizeAllPatches, additionalBlocksPerPatch, threadsPerBlock
    )
    synchronize()

    # GPU-Array auf die CPU übertragen und `unique` anwenden
    b = Array{Array{Int64}, 1}()
    for i in 1:sizeAllPatches
        # Übertragen Sie die Zeile des GPU-Arrays auf die CPU
        cpu_array = collect(d_allTriangleNodesFromPatch_Array[i, :])
        # Wenden Sie `unique` auf das CPU-Array an
        push!(b, unique(cpu_array))
    end
    return b
end

# create PatchOneRing
function create_PatchOneRing(all_patches,grid)
    all_patchesArray = vec(permutedims(reshape(permutedims(all_patches),1,length(all_patches))))
    tNfP = mergeTriangleNodesfromPatch(all_patches,grid) 
    a = Array{Array{Int64},1}()
    d = Dict{Array{Int64},Array{Array{Int64},1}}()
    for i in 1:size(all_patches)[1]
        for j in tNfP[i,1]
            if j != 0
                for ii in 1:size(all_patches)[1]
                    if j in tNfP[ii,1]
                        push!(a,all_patches[ii,:])
                    end
                end 
            end
        end 
        filter!(e->e≠all_patches[i,:],a)
        push!(d,all_patches[i,:]=>unique(a))
        a = Array{Array{Int64},1}()
    end 
    d = sort(d)
    matrix = zeros(Int64,size(all_patches)[1],(size(all_patches)[1]-1)*(size(all_patches[1,:])[1]))
    c=0
    for (key,value) in d
        c +=1
        k=0
        for i in 1:size(d[key])[1]
            for j in 1:size(all_patches[1,:])[1]
                k +=1
                matrix[c,k]=d[key][i][j]
            end
        end 
    end
    return matrix 
end

function parallel_create_PatchOneRing(blocksPerGrid, threadsPerBlock, d_all_patches, d_cells, d_allTriangleNodesFromPatch_Array, amountOfTriangleinOnePatch, sizeAllPatches, additionalBlocksPerPatch)
    b =  parallel_mergeTriangleNodesfromPatchAndUnique(blocksPerGrid, threadsPerBlock, d_all_patches, d_cells, d_allTriangleNodesFromPatch_Array, amountOfTriangleinOnePatch, sizeAllPatches, additionalBlocksPerPatch)
    a = Array{Array{Int64},1}()
    d = Dict{Int64,Array{Array{Int64},1}}()
    counterArray = Array{Int64,1}()
    for i in 1:sizeAllPatches
        #for j in b[i,1]
        counter = 0
        for ii in 1:sizeAllPatches
            indices =  findfirst(x->x in b[i,1], b[ii,1])
            if (i != ii && !isnothing(indices) && indices != size(b[ii,1])[1])
                push!(a,d_all_patches[ii,:])
                counter += 1
            end 
        end 
        #end 
        #filter!(e->e≠d_all_patches[i,:],a)
        push!(counterArray,counter)
        push!(d,i=>unique(a))
        a = Array{Array{Int64},1}()
    end 
    d = sort(d)
    maxAmountofAddedNeighbourPatches = findmax(counterArray) 
    matrix_of_d = Array{Int64}(undef,0,(maxAmountofAddedNeighbourPatches[1]*(amountOfTriangleinOnePatch)))
    for (key,value) in d
        vec_d = vec(hcat(d[key]...))
        vec_d_withZeros = vcat(vec_d,zeros(Int,(maxAmountofAddedNeighbourPatches[1]*(amountOfTriangleinOnePatch)-length(vec_d))))
        matrix_of_d = vcat(matrix_of_d,reshape(vec_d_withZeros,1,(maxAmountofAddedNeighbourPatches[1]*(amountOfTriangleinOnePatch))))
    end 
    return matrix_of_d
end

function parallel_create_PatchOneRing_New(blocksPerGrid, threadsPerBlock, d_all_patches, d_cells, d_allTriangleNodesFromPatch_Array, amountOfTriangleinOnePatch, sizeAllPatches, additionalBlocksPerPatch)
    b =  parallel_mergeTriangleNodesfromPatchAndUnique(blocksPerGrid, threadsPerBlock, d_all_patches, d_cells, d_allTriangleNodesFromPatch_Array, amountOfTriangleinOnePatch, sizeAllPatches, additionalBlocksPerPatch)
    a = Array{Int64,1}()
    d = Dict{Int64,Array{Int64,1}}()
    counterArray = Array{Int64,1}()
    for i in 1:sizeAllPatches
        #for j in b[i,1]
        counter = 0
        for ii in 1:sizeAllPatches
            indices =  findfirst(x->x in b[i,1], b[ii,1])
            if (i != ii && !isnothing(indices) && indices != size(b[ii,1])[1])
                push!(a,ii)
                counter += 1
            end 
        end 
        #end 
        #filter!(e->e≠d_all_patches[i,:],a)
        push!(counterArray,counter)
        push!(d,i=>a)
        a = Array{Int64,1}()
    end 
    d = sort(d)
    maxAmountofAddedNeighbourPatches = findmax(counterArray) 
    matrix_of_d = Array{Int64}(undef,0,(maxAmountofAddedNeighbourPatches[1]))
    for (key,value) in d
        vec_d = vec(hcat(d[key]...))
        vec_d_withZeros = vcat(vec_d,zeros(Int,(maxAmountofAddedNeighbourPatches[1]-length(vec_d))))
        matrix_of_d = vcat(matrix_of_d,reshape(vec_d_withZeros,1,(maxAmountofAddedNeighbourPatches[1])))
    end 
    return matrix_of_d
end
end # end of module
